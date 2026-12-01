import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from asl_data.augment import X_COLUMNS
from asl_data.utils import mediapipe_utils as mpfs
from asl_data.utils.mediapipe_utils import (
    HAND_POINTS,
    LEFT_HAND_START,
    POSE_VALUES,
    RIGHT_HAND_START,
    XYZ,
)
from asl_data.utils.videos import ACTIONS_FILE, list_videos, replace_with_retry

# Train and predict on the GPU when there is one
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_timestamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def load_actions(data_path):
    """The action list written by CollectData. Its order sets the model's class indices."""
    actions_file = os.path.join(data_path, ACTIONS_FILE)
    if not os.path.exists(actions_file):
        raise SystemExit(f'{actions_file} not found. Run CollectData() first.')
    with open(actions_file, encoding='utf-8') as f:
        return np.array([line.strip() for line in f if line.strip()])

def CollectData(max_videos=100, show=False):
    """Extract keypoints from the first max_videos videos in VIDEO_PATH.

    Every WORD_n.mp4 is one record: DATA_PATH/WORD/n.npy, an array of shape
    (frames, 1662) holding all of that video's frames. The words of those
    videos become the action list, saved to DATA_PATH/actions.txt for train.py
    and Real_Time. Videos already saved are skipped. show=True displays each
    frame (press q to stop).
    """
    print('Collecting Data')
    load_dotenv()
    # Path for exported data, numpy arrays
    data_path = os.getenv('DATA_PATH')
    # Folder with the WORD_n.mp4 videos
    video_path = os.getenv('VIDEO_PATH', 'data')
    print(f'Video path: {os.path.abspath(video_path)}')
    print(f'Data path:  {os.path.abspath(data_path)}')

    all_videos = list_videos(video_path)
    videos = all_videos[:max_videos]
    actions = sorted({word for word, _, _ in videos})
    print(f'{len(all_videos)} videos in the video folder, using the first {len(videos)}')
    print(f'Actions ({len(actions)}): {actions}')

    os.makedirs(data_path, exist_ok=True)
    with open(os.path.join(data_path, ACTIONS_FILE), 'w', encoding='utf-8') as f:
        f.write('\n'.join(actions) + '\n')

    if show:
        cv2.namedWindow("Video Feed", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Video Feed", 1024, 768)

    for action, sequence, video in videos:
        out_file = os.path.join(data_path, action, f'{sequence}.npy')
        if os.path.exists(out_file):
            continue  # already collected

        keypoints = []
        cap = cv2.VideoCapture(str(video))
        # New Holistic per video so tracking doesn't carry over from the previous clip
        with mpfs.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # Make detections
                image, results = mpfs.mediapipe_detection(frame, holistic)
                keypoints.append(mpfs.extract_keypoints(results))

                if show:
                    mpfs.draw_styled_landmarks(image, results)
                    cv2.putText(image, 'Collecting frames for {} Video Number {} Frame {}'.format(action, sequence, len(keypoints)), (15,12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.imshow('Video Feed', image)
                    # Break gracefully
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        cap.release()
                        cv2.destroyAllWindows()
                        print('Stopped')
                        return
        cap.release()

        if not keypoints:
            print(f'  warning: no frames read from {video}')
            continue
        # Save to a temp file, then rename it, so a run stopped midway
        # never leaves a half-written record that would be skipped next time
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        tmp_file = out_file[:-len('.npy')] + '.tmp.npy'
        np.save(tmp_file, np.array(keypoints, dtype='float32'))
        replace_with_retry(tmp_file, out_file)
        print(f'  {action}/{sequence}.npy: {len(keypoints)} frames  ({video.name})')

    if show:
        cv2.destroyAllWindows()

# Layer sizes. The default is wide enough for thousands of words; the legacy
# sizes are those of models saved before the sizes were stored in checkpoints.
LSTM_SIZES = (256, 256, 256)
DENSE_SIZES = (256,)
LEGACY_LSTM_SIZES = (64, 128, 64)
LEGACY_DENSE_SIZES = (64, 32)

# MediaPipe pose points used to place and size the signer
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
# Assumed for a video where the shoulders are never found: a signer in the
# middle of the image whose shoulders span 0.4 of its width (the median in
# the ASL Citizen records is 0.41)
TYPICAL_SHOULDER_WIDTH = 0.4


def normalize_to_body(x):
    """Express every point relative to the signer's body instead of the image.

    x is a padded batch, shape (videos, frames, 1662). For each video, the
    center between the shoulders (averaged over the frames where MediaPipe
    found both shoulders) becomes (0, 0), and the average shoulder width
    becomes 1: x and y become (value - center) / width, z becomes z / width.
    So a signer who stands off to one side, or sits closer to the camera,
    gives the same numbers as one in the middle at the usual distance.

    One center and width per video, not per frame, so the body's own
    movement (leaning, turning) is kept. Frames without shoulders (padding,
    missed detections) do not count toward them. Undetected points stay
    zero and pose visibility is unchanged. Returns a new tensor.
    """
    left = x[..., LEFT_SHOULDER * POSE_VALUES:LEFT_SHOULDER * POSE_VALUES + 3]
    right = x[..., RIGHT_SHOULDER * POSE_VALUES:RIGHT_SHOULDER * POSE_VALUES + 3]
    found = ((left != 0).any(-1) & (right != 0).any(-1)).to(x.dtype)  # (videos, frames)
    count = found.sum(1)
    frames_used = count.clamp(min=1)
    center = (((left[..., :2] + right[..., :2]) / 2) * found[..., None]).sum(1) / frames_used[:, None]
    width = (torch.linalg.vector_norm(left[..., :2] - right[..., :2], dim=-1) * found).sum(1) / frames_used
    has_body = count > 0
    center = torch.where(has_body[:, None], center, torch.full_like(center, 0.5))
    width = torch.where(has_body, width, torch.full_like(width, TYPICAL_SHOULDER_WIDTH)).clamp(min=1e-3)

    columns = torch.as_tensor(X_COLUMNS, device=x.device)
    px, py, pz = x[..., columns], x[..., columns + 1], x[..., columns + 2]
    missing = (px == 0) & (py == 0) & (pz == 0)
    width = width[:, None, None]
    out = x.clone()
    out[..., columns] = torch.where(missing, 0, (px - center[:, None, None, 0]) / width)
    out[..., columns + 1] = torch.where(missing, 0, (py - center[:, None, None, 1]) / width)
    out[..., columns + 2] = torch.where(missing, 0, pz / width)
    return out


# Hand points that set a hand's size: the wrist and the middle finger's
# knuckle, a distance that stays the same whatever the fingers do
WRIST, MIDDLE_KNUCKLE = 0, 9
HAND_SHAPE_VALUES = 2 * HAND_POINTS * XYZ  # 126: both hands, x y z per point


def hand_shapes(x):
    """Each hand's shape on its own, apart from where the hand is.

    x is a batch of frames, shape (..., 1662). For each hand and frame,
    every point is measured from that hand's wrist and divided by the hand's
    size (wrist to middle knuckle), so the same handshape gives the same
    numbers anywhere in the image and for any size of hand. The hand's
    turn (which way it points, palm in or out) is kept, since it is part of
    the sign. Returns (..., 126): left hand then right, x y z per point;
    zeros for a hand MediaPipe did not find.
    """
    shapes = []
    for start in (LEFT_HAND_START, RIGHT_HAND_START):
        hand = x[..., start:start + HAND_POINTS * XYZ].unflatten(-1, (HAND_POINTS, XYZ))
        found = (hand != 0).any(-1).any(-1)[..., None, None]
        size = torch.linalg.vector_norm(hand[..., MIDDLE_KNUCKLE, :] - hand[..., WRIST, :], dim=-1)
        shape = (hand - hand[..., WRIST:WRIST + 1, :]) / size.clamp(min=1e-4)[..., None, None]
        shapes.append(torch.where(found, shape, 0).flatten(-2))
    return torch.cat(shapes, dim=-1)


def frame_velocity(x):
    """How much every value changed since the previous frame, for a batch of
    frames shaped (..., frames, values). The first frame has no motion (0).
    A value that is 0 (not detected, or padding) in either of the two frames
    gives 0, so a hand appearing or vanishing is not read as a jump."""
    previous = torch.cat([x[..., :1, :], x[..., :-1, :]], dim=-2)
    both_found = (x != 0) & (previous != 0)
    return torch.where(both_found, x - previous, 0)


def prepare_frames(x, body_norm=False, hand_norm=False, velocity=False):
    """The frames as the model reads them, before standardizing: placed
    relative to the body if body_norm, with hand_shapes appended (126 more
    values per frame) if hand_norm, then, if velocity, the frame_velocity of
    all of these appended (doubling the values per frame)."""
    if body_norm:
        x = normalize_to_body(x)
    if hand_norm:
        x = torch.cat([x, hand_shapes(x)], dim=-1)
    if velocity:
        x = torch.cat([x, frame_velocity(x)], dim=-1)
    return x


class SignLSTM(nn.Module):
    """Three stacked LSTMs (default 256 -> 256 -> 256), then hidden Dense layers
    (default one of 256) -> one output per action.

    Takes a padded batch plus each sequence's real frame count. Packing the
    batch makes the LSTMs skip the padding, so every video keeps its own length.

    Inputs are standardized with the training data's per-feature mean and std
    (set by train.py, saved with the model). Without this the raw keypoints differ
    too little between words for the LSTM to learn.

    The model always takes full frames of n_features numbers (1662 from
    extract_keypoints). feature_index, if given, lists the frame columns it
    actually uses (see mediapipe_utils.feature_indices); the rest are dropped
    after standardizing. It is saved with the model, so callers never need to
    select columns themselves.

    lstm_dropout, if above 0, randomly zeroes that share of each LSTM's output
    (per frame) before the next LSTM, during training only. It has no weights,
    so it does not change what is saved, and has no effect on predictions.

    bidirectional=True makes each LSTM read the video both forward and
    backward. Each layer then passes both readings, side by side, to the
    next, and the head sees the forward reading's state at the last frame
    joined with the backward reading's state at the first frame, so the
    start of the sign counts as much as the end.

    body_norm=True first places each video relative to the signer's body
    (normalize_to_body), before standardizing. It has no weights; it is
    saved with the model so predictions get the same treatment.

    hand_norm=True adds each hand's shape apart from its position
    (hand_shapes) as 126 more inputs per frame, after the columns chosen
    by feature_index. Also saved with the model.

    velocity=True adds, for every input above, how much it changed since
    the previous frame (frame_velocity), doubling the inputs: the model
    gets how fast and which way each point moves directly instead of
    working it out from positions. Also saved with the model.
    """
    def __init__(self, n_features, n_classes, lstm_sizes=LSTM_SIZES, dense_sizes=DENSE_SIZES,
                 feature_index=None, lstm_dropout=0.0, bidirectional=False, body_norm=False, hand_norm=False, velocity=False):
        super().__init__()
        self.body_norm = body_norm
        self.hand_norm = hand_norm
        self.velocity = velocity
        # Values per frame after prepare_frames: positions (frame columns,
        # then hand shapes), then their velocities if velocity
        n_positions = n_features + (HAND_SHAPE_VALUES if hand_norm else 0)
        n_prepared = n_positions * (2 if velocity else 1)
        self.lstm_sizes = tuple(lstm_sizes)
        self.dense_sizes = tuple(dense_sizes)
        self.bidirectional = bidirectional
        directions = 2 if bidirectional else 1
        self.lstm_dropout = lstm_dropout
        self.between_lstms = nn.Dropout(lstm_dropout)
        self.register_buffer('feature_mean', torch.zeros(n_prepared))
        self.register_buffer('feature_std', torch.ones(n_prepared))
        if feature_index is None:
            self.feature_index = None
            n_inputs = n_prepared
        else:
            # The chosen frame columns, then every hand shape value, then
            # the velocity of each of those
            index = list(feature_index) + list(range(n_features, n_positions))
            if velocity:
                index += [i + n_positions for i in index]
            self.register_buffer('feature_index', torch.as_tensor(index, dtype=torch.long))
            n_inputs = len(index)
        l1, l2, l3 = self.lstm_sizes
        self.lstm1 = nn.LSTM(n_inputs, l1, batch_first=True, bidirectional=bidirectional)
        self.lstm2 = nn.LSTM(l1 * directions, l2, batch_first=True, bidirectional=bidirectional)
        self.lstm3 = nn.LSTM(l2 * directions, l3, batch_first=True, bidirectional=bidirectional)
        # Each hidden Dense layer: Dropout (regularization) -> Linear -> ReLU.
        # This keeps the layer order (and saved weight names) of legacy models.
        layers, width = [], l3 * directions
        for size in self.dense_sizes:
            layers += [nn.Dropout(0.3), nn.Linear(width, size), nn.ReLU()]
            width = size
        # Output classes (softmax is applied by the loss / in predict)
        layers.append(nn.Linear(width, n_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x, lengths):
        x = prepare_frames(x, self.body_norm, self.hand_norm, self.velocity)
        x = (x - self.feature_mean) / self.feature_std
        if self.feature_index is not None:
            x = x.index_select(-1, self.feature_index)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm1(packed)
        packed, _ = self.lstm2(self._drop(packed))
        _, (h_n, _) = self.lstm3(self._drop(packed))
        if self.bidirectional:
            # Forward state at the last real frame, backward state at the first
            return self.head(torch.cat([h_n[-2], h_n[-1]], dim=1))
        return self.head(h_n[-1])  # hidden state at each video's last real frame

    def _drop(self, packed):
        """Dropout on a packed sequence's frames (its .data holds only real frames, no padding)."""
        return packed._replace(data=self.between_lstms(packed.data))

def make_batch(sequences):
    """Pad a list of (frames, 1662) arrays into one tensor; also return the real lengths."""
    lengths = torch.tensor([len(s) for s in sequences])
    x = pad_sequence([torch.as_tensor(s, dtype=torch.float32) for s in sequences], batch_first=True)
    return x, lengths

def predict(model, sequences):
    """Class probabilities, shape (len(sequences), n_actions), for a list of (frames, 1662) arrays."""
    model.eval()
    with torch.no_grad():
        x, lengths = make_batch(sequences)
        return torch.softmax(model(x.to(DEVICE), lengths), dim=1).cpu().numpy()

def load_trained_model(model_path=None):
    """Load a model saved by train.py (default: newest best_model_*.pt). Returns (model, actions)."""
    if model_path is None:
        saved = sorted(Path('.').glob('best_model_*.pt'))
        if not saved:
            raise SystemExit('No best_model_*.pt found. Run asl-train first.')
        model_path = saved[-1]
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model = SignLSTM(checkpoint['n_features'], len(checkpoint['actions']),
                     lstm_sizes=checkpoint.get('lstm_sizes', LEGACY_LSTM_SIZES),
                     dense_sizes=checkpoint.get('dense_sizes', LEGACY_DENSE_SIZES),
                     # Models saved before feature sets existed use every column
                     feature_index=checkpoint.get('feature_index'),
                     # Models saved before bidirectional existed read forward only
                     bidirectional=checkpoint.get('bidirectional', False),
                     # Models saved before body normalization existed use image positions
                     body_norm=checkpoint.get('body_norm', False),
                     hand_norm=checkpoint.get('hand_norm', False),
                     velocity=checkpoint.get('velocity', False)).to(DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print(f'Loaded {model_path}')
    return model, np.array(checkpoint['actions'])

def detect_for_display(frame, holistic):
    """Run MediaPipe on a camera frame as filmed, then mirror only the image
    shown on screen. Returns (display image with landmarks, results).

    The training videos are not mirrored, so the model must get unmirrored
    keypoints: from a mirrored frame a right-handed signer looks left-handed.
    The display is mirrored so the preview moves like a mirror."""
    image, results = mpfs.mediapipe_detection(frame, holistic)
    mpfs.draw_styled_landmarks(image, results)
    return cv2.flip(image, 1), results

def Real_Time():
    print('ReaL time detecting---------------------------')
    # 1. New detection variables
    sequence = []
    threshold = 0.8
    # Newest best_model_*.pt, with the actions list it was trained on
    model, actions = load_trained_model()
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)
    # Resize the window to the desired dimensions (width, height)
    cv2.resizeWindow("Camera Feed", 1024, 768)
    # Set mediapipe model 
    with mpfs.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            for num in range(30):
                # Read feed
                ret, frame = cap.read()

                if ret:
                    # Detect on the frame as filmed; only the preview is mirrored
                    image, results = detect_for_display(frame, holistic)
                    if num == 0: 
                            cv2.putText(image, 'Start Signing', (120,200), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
                            # Show to screen
                            cv2.imshow('Camera Feed', image)
                            cv2.waitKey(2000)
                    else: 
                            cv2.putText(image, 'Interpreting...', (15,12), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                            # Show to screen
                            cv2.imshow('Camera Feed', image)
                    # 2. Prediction logic
                    keypoints = mpfs.extract_keypoints(results)
                    sequence.append(keypoints)
                    sequence = sequence[-30:]
                    
                    if len(sequence) == 30:
                        res = predict(model, [np.array(sequence)])[0]
                        print(res)
                        print(np.argmax(res))
                        if res[np.argmax(res)] > threshold: 
                            print(actions[np.argmax(res)])
                            # cap.release()
                            # cv2.destroyAllWindows()
                # break      
                # Break gracefully
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
        cap.release()
        cv2.destroyAllWindows()
       
def main():
    # pass
    # Real_Time()
    # CollectData()   
    print('Training is in train.py: uv run asl-train')

if __name__ == "__main__":
    main()