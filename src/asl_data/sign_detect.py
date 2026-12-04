import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from asl_data.augment import MIRROR_COLUMNS, X_COLUMNS
from asl_data.utils import mediapipe_utils as mpfs
from asl_data.utils.mediapipe_utils import (
    HAND_POINTS,
    LEFT_HAND_START,
    POSE_POINTS,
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
                    cv2.putText(image, f'Collecting frames for {action} Video Number {sequence} Frame {len(keypoints)}', (15,12),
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


def normalize_to_body(x, level=False):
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

    level=True also turns each video about that center so the line between
    the shoulders (averaged like the center) is level, undoing a leaning
    signer or a tilted camera.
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
    # The smallest turn that makes the shoulder line horizontal, whichever
    # side of the image each shoulder is on (a mirrored webcam swaps them)
    line = ((left[..., :2] - right[..., :2]) * found[..., None]).sum(1)
    side = torch.where(line[:, 0] < 0, -1.0, 1.0).to(x.dtype)
    angle = torch.atan2(line[:, 1] * side, line[:, 0] * side) if level else torch.zeros_like(width)
    cos, sin = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]

    columns = torch.as_tensor(X_COLUMNS, device=x.device)
    px, py, pz = x[..., columns], x[..., columns + 1], x[..., columns + 2]
    missing = (px == 0) & (py == 0) & (pz == 0)
    width = width[:, None, None]
    dx, dy = px - center[:, None, None, 0], py - center[:, None, None, 1]
    out = x.clone()
    out[..., columns] = torch.where(missing, 0, (cos * dx + sin * dy) / width)
    out[..., columns + 1] = torch.where(missing, 0, (cos * dy - sin * dx) / width)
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


# Pose points MediaPipe often guesses when they are hidden or outside the
# image; it marks them with low visibility
MIN_VISIBILITY = 0.5
# Each hand's pose wrist and pose finger points, kept whatever their
# visibility while that hand is found (MediaPipe's left hand is at pose 15)
POSE_HAND_POINTS = ((LEFT_HAND_START, (15, 17, 19, 21)), (RIGHT_HAND_START, (16, 18, 20, 22)))
# Longest run of frames in which a lost hand is filled in (95% of the gaps
# in ASL Citizen are this short); longer ones are the hand really gone
MAX_HAND_GAP = 10
# Frames kept on each side of the signing part when trimming the rest frames
REST_MARGIN = 2
# Hand points measured from the face: wrist, thumb tip, index tip, middle tip
HAND_FACE_POINTS = (0, 4, 8, 12)
NOSE, MOUTH_LEFT, MOUTH_RIGHT = 0, 9, 10
HAND_FACE_VALUES = 2 * len(HAND_FACE_POINTS) * 2 * 2  # hands x points x (nose, mouth) x (x, y)
FOUND_FLAG_VALUES = 2  # left hand found, right hand found


def _hands_found(x):
    """(..., frames, 2): whether MediaPipe found the left and the right hand."""
    return torch.stack([x[..., start:start + HAND_POINTS * XYZ].ne(0).any(-1)
                        for start in (LEFT_HAND_START, RIGHT_HAND_START)], dim=-1)


def mask_hidden_pose(x):
    """Pose points with visibility under MIN_VISIBILITY become undetected
    (x, y, z set to 0), so the model is not taught MediaPipe's guesses for
    an arm outside the image. A wrist and its finger points are kept while
    their hand is found: the hand itself shows where they are. The
    visibility values stay. x is (..., 1662); returns a new tensor."""
    pose = x[..., :POSE_POINTS * POSE_VALUES].unflatten(-1, (POSE_POINTS, POSE_VALUES))
    hidden = pose[..., 3] < MIN_VISIBILITY
    found = _hands_found(x)
    for side, (_, points) in enumerate(POSE_HAND_POINTS):
        hidden[..., list(points)] &= ~found[..., side:side + 1]
    out = x.clone()
    out_pose = out[..., :POSE_POINTS * POSE_VALUES].unflatten(-1, (POSE_POINTS, POSE_VALUES))
    out_pose[..., :3] = torch.where(hidden[..., None], 0, pose[..., :3])
    out[..., :POSE_POINTS * POSE_VALUES] = out_pose.flatten(-2)
    return out


def fill_hand_gaps(x, max_gap=MAX_HAND_GAP):
    """Fill in a hand MediaPipe lost for up to max_gap frames (often in fast
    motion), moving it in a straight line from the last frame before the
    gap to the first frame after it. Gaps at the start or end of a video
    (or before padding) are not filled: there is nothing on both sides.
    x is (videos, frames, 1662); returns a new tensor."""
    n_frames = x.shape[1]
    t = torch.arange(n_frames, device=x.device)
    out = x.clone()
    for side, (start, _) in enumerate(POSE_HAND_POINTS):
        hand = x[..., start:start + HAND_POINTS * XYZ]
        found = hand.ne(0).any(-1)  # (videos, frames)
        before = torch.where(found, t, -1).cummax(1).values
        after = torch.where(found, t, n_frames).flip(1).cummin(1).values.flip(1)
        fill = ~found & (before >= 0) & (after < n_frames) & (after - before - 1 <= max_gap)
        a = hand.gather(1, before.clamp(0, n_frames - 1)[..., None].expand_as(hand))
        b = hand.gather(1, after.clamp(0, n_frames - 1)[..., None].expand_as(hand))
        weight = ((t - before) / (after - before).clamp(min=1)).to(x.dtype)[..., None]
        out[..., start:start + HAND_POINTS * XYZ] = torch.where(fill[..., None], a + (b - a) * weight, hand)
    return out


def cut_rest_frames(x, lengths, margin=REST_MARGIN):
    """Cut each video to the frames where a hand is found, plus margin frames
    on each side: ASL Citizen signers start and end with their hands down
    (no hand found in ~97% of those frames). A video with no hand found is
    kept whole. x is (videos, frames, values) padded with zeros after each
    video's length; returns (trimmed x, new lengths), still padded."""
    n_frames = x.shape[1]
    lengths = lengths.to(x.device)
    t = torch.arange(n_frames, device=x.device)
    active = _hands_found(x).any(-1) & (t < lengths[:, None])
    any_active = active.any(1)
    first = torch.where(any_active, active.int().argmax(1), 0)
    last = torch.where(any_active, n_frames - 1 - active.flip(1).int().argmax(1), lengths - 1)
    start = (first - margin).clamp(min=0)
    end = torch.minimum(last + margin, lengths - 1)
    new_lengths = end - start + 1
    index = (start[:, None] + t).clamp(max=n_frames - 1)
    out = x.gather(1, index[..., None].expand_as(x))
    out = torch.where((t < new_lengths[:, None])[..., None], out, 0)
    return out[:, :int(new_lengths.max())], new_lengths


def hand_face_offsets(x):
    """Where each hand is relative to the face, the place that tells many
    signs apart (forehead, chin, chest): HAND_FACE_POINTS of each hand
    measured from the nose and from the mouth center (pose points), x and
    y. In shoulder widths when x is body-normalized. Returns (..., 32): left
    hand then right; zeros where the hand or that face point is missing."""
    def pose_xy(point):
        return x[..., point * POSE_VALUES:point * POSE_VALUES + 2]
    nose = pose_xy(NOSE)
    mouth = (pose_xy(MOUTH_LEFT) + pose_xy(MOUTH_RIGHT)) / 2
    nose_found = nose.ne(0).any(-1)[..., None]
    mouth_found = (pose_xy(MOUTH_LEFT).ne(0).any(-1) & pose_xy(MOUTH_RIGHT).ne(0).any(-1))[..., None]
    found = _hands_found(x)
    values = []
    for side, (start, _) in enumerate(POSE_HAND_POINTS):
        hand = x[..., start:start + HAND_POINTS * XYZ].unflatten(-1, (HAND_POINTS, XYZ))
        points = hand[..., list(HAND_FACE_POINTS), :2]  # (..., 4, 2)
        hand_found = found[..., side, None, None]
        from_nose = torch.where(hand_found & nose_found[..., None], points - nose[..., None, :], 0)
        from_mouth = torch.where(hand_found & mouth_found[..., None], points - mouth[..., None, :], 0)
        values.append(torch.stack([from_nose, from_mouth], dim=-2).flatten(-3))
    return torch.cat(values, dim=-1)


def left_hand_leads(x):
    """(videos,) bool: whether each video's left hand moves more than its
    right. A hand's movement is how far its wrist travels between frames
    where the hand is found. x is (videos, frames, 1662)."""
    travel = []
    for start, _ in POSE_HAND_POINTS:
        wrist = x[..., start:start + XYZ]
        found = x[..., start:start + HAND_POINTS * XYZ].ne(0).any(-1)
        both = found[:, 1:] & found[:, :-1]
        step = torch.linalg.vector_norm(wrist[:, 1:, :2] - wrist[:, :-1, :2], dim=-1)
        travel.append((step * both).sum(1))
    return travel[0] > travel[1]


def to_dominant_right(x):
    """Mirror (augment.mirror_frames) each video whose left hand moves more
    than its right (left_hand_leads), so the hand doing most of the sign is
    always the right one and the model learns each sign once, not once per
    handedness. x is (videos, frames, 1662); returns a new tensor."""
    left_leads = left_hand_leads(x)
    mirrored = x[..., torch.as_tensor(MIRROR_COLUMNS, device=x.device)]
    columns = torch.as_tensor(X_COLUMNS, device=x.device)
    px, py, pz = mirrored[..., columns], mirrored[..., columns + 1], mirrored[..., columns + 2]
    missing = (px == 0) & (py == 0) & (pz == 0)
    mirrored[..., columns] = torch.where(missing, 0, 1 - px)
    return torch.where(left_leads[:, None, None], mirrored, x)


# Smoothing weights for the previous, current and next frame
SMOOTHING = (0.25, 0.5, 0.25)


def smooth_frames(x):
    """Average every value with its neighbours in time (SMOOTHING weights)
    to take out MediaPipe's frame-to-frame jitter. A neighbour that is 0
    (not detected, or padding) does not count and the weights of the rest
    are rescaled; a value that is 0 stays 0. x is (videos, frames, values)."""
    found = x.ne(0).to(x.dtype)
    zeros = torch.zeros_like(x[:, :1])
    previous, following = torch.cat([zeros, x[:, :-1]], dim=1), torch.cat([x[:, 1:], zeros], dim=1)
    found_prev, found_next = torch.cat([zeros, found[:, :-1]], dim=1), torch.cat([found[:, 1:], zeros], dim=1)
    a, b, c = SMOOTHING
    total = a * previous * found_prev + b * x + c * following * found_next
    weight = a * found_prev + b * found + c * found_next
    return torch.where(found.bool(), total / weight.clamp(min=1e-6), 0)


# Each finger's points from its knuckle to its tip (thumb, index, middle, ring, pinky)
FINGERS = tuple(tuple(range(1 + 4 * f, 5 + 4 * f)) for f in range(5))
FINGER_ANGLE_VALUES = 2 * (5 * 3 + 4)  # per hand: 3 joints per finger, 4 spreads between fingers


def _cosine(a, b):
    norms = torch.linalg.vector_norm(a, dim=-1) * torch.linalg.vector_norm(b, dim=-1)
    return (a * b).sum(-1) / norms.clamp(min=1e-6)


def finger_joint_angles(x):
    """How each hand is shaped, as angles that stay the same wherever the
    hand is, however big it is and however it is turned: for every finger
    joint (3 per finger, the first at the knuckle measured from the wrist)
    the cosine of the angle between the bones on either side (1 straight,
    0 bent at a right angle), then for each pair of neighbouring fingers
    the cosine of the angle between them (knuckle to tip). Returns (..., 38):
    left hand then right; zeros for a hand MediaPipe did not find."""
    values = []
    for start, _ in POSE_HAND_POINTS:
        hand = x[..., start:start + HAND_POINTS * XYZ].unflatten(-1, (HAND_POINTS, XYZ))
        found = hand.ne(0).any(-1).any(-1)[..., None]
        angles = []
        for finger in FINGERS:
            chain = (WRIST, *finger)
            for i in range(1, 4):
                bone_in = hand[..., chain[i], :] - hand[..., chain[i - 1], :]
                bone_out = hand[..., chain[i + 1], :] - hand[..., chain[i], :]
                angles.append(_cosine(bone_in, bone_out))
        direction = [hand[..., f[-1], :] - hand[..., f[0], :] for f in FINGERS]
        angles += [_cosine(direction[i], direction[i + 1]) for i in range(4)]
        values.append(torch.where(found, torch.stack(angles, dim=-1), 0))
    return torch.cat(values, dim=-1)


def prepare_frames(x, lengths, body_norm=False, hand_norm=False, velocity=False,
                   fill_hands=False, trim_rest=False, hand_face=False, visibility_mask=False,
                   found_flags=False, dominant_hand=False, smooth=False, level_shoulders=False,
                   finger_angles=False):
    """The frames as the model reads them, before standardizing, in this
    order: hidden pose points dropped (mask_hidden_pose) if visibility_mask,
    short hand gaps filled (fill_hand_gaps) if fill_hands, rest frames cut
    (cut_rest_frames) if trim_rest, turned to the dominant right hand
    (to_dominant_right) if dominant_hand, smoothed (smooth_frames) if
    smooth, placed relative to the body if body_norm (with the shoulders
    made level if level_shoulders);
    then appended: hand_shapes (126 values) if hand_norm, hand_face_offsets
    (32) if hand_face, finger_joint_angles (38) if finger_angles, and if velocity the frame_velocity of all of these (doubling
    the values). Last, if found_flags, 2 values saying whether the left and
    the right hand were found (1) or not (0) in each frame: after body_norm
    a missing hand's (0, 0) is the middle of the chest, where hands often
    are, so the model needs to be told. They get no velocity. x is
    (videos, frames, 1662); returns (x, lengths)."""
    if visibility_mask:
        x = mask_hidden_pose(x)
    if fill_hands:
        x = fill_hand_gaps(x)
    if trim_rest:
        x, lengths = cut_rest_frames(x, lengths)
    if dominant_hand:
        x = to_dominant_right(x)
    if smooth:
        x = smooth_frames(x)
    # Read before body_norm, which moves a hand at the chest center to (0, 0)
    found = _hands_found(x).to(x.dtype) if found_flags else None
    if body_norm:
        x = normalize_to_body(x, level=level_shoulders)
    extra = []
    if hand_norm:
        extra.append(hand_shapes(x))
    if hand_face:
        extra.append(hand_face_offsets(x))
    if finger_angles:
        extra.append(finger_joint_angles(x))
    x = torch.cat([x, *extra], dim=-1)
    if velocity:
        x = torch.cat([x, frame_velocity(x)], dim=-1)
    if found_flags:
        x = torch.cat([x, found], dim=-1)
    return x, lengths


# prepare_frames' options, each saved with a model under this name
PREPARATION_OPTIONS = ('body_norm', 'hand_norm', 'velocity', 'fill_hands', 'trim_rest', 'hand_face',
                       'visibility_mask', 'found_flags', 'dominant_hand', 'smooth', 'level_shoulders',
                       'finger_angles')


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

    visibility_mask, fill_hands, trim_rest and hand_face clean the frames
    and add where the hands are relative to the face; found_flags adds
    whether each hand was found; dominant_hand, smooth, level_shoulders and
    finger_angles turn, smooth and level the frames and add how each
    finger bends (see prepare_frames).
    Saved with the model too, so live predictions get the same treatment.
    """
    def __init__(self, n_features, n_classes, lstm_sizes=LSTM_SIZES, dense_sizes=DENSE_SIZES,
                 feature_index=None, lstm_dropout=0.0, body_norm=False, hand_norm=False, velocity=False,
                 fill_hands=False, trim_rest=False, hand_face=False, visibility_mask=False,
                 found_flags=False, dominant_hand=False, smooth=False, level_shoulders=False,
                 finger_angles=False):
        super().__init__()
        self.body_norm = body_norm
        self.hand_norm = hand_norm
        self.velocity = velocity
        self.fill_hands = fill_hands
        self.trim_rest = trim_rest
        self.hand_face = hand_face
        self.visibility_mask = visibility_mask
        self.found_flags = found_flags
        self.dominant_hand = dominant_hand
        self.smooth = smooth
        self.level_shoulders = level_shoulders
        self.finger_angles = finger_angles
        # Values per frame after prepare_frames: positions (frame columns,
        # then hand shapes, then hand-to-face), then their velocities if velocity
        n_positions = (n_features + (HAND_SHAPE_VALUES if hand_norm else 0)
                       + (HAND_FACE_VALUES if hand_face else 0)
                       + (FINGER_ANGLE_VALUES if finger_angles else 0))
        n_prepared = n_positions * (2 if velocity else 1) + (FOUND_FLAG_VALUES if found_flags else 0)
        self.lstm_sizes = tuple(lstm_sizes)
        self.dense_sizes = tuple(dense_sizes)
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
            if found_flags:
                index += list(range(n_prepared - FOUND_FLAG_VALUES, n_prepared))
            self.register_buffer('feature_index', torch.as_tensor(index, dtype=torch.long))
            n_inputs = len(index)
        l1, l2, l3 = self.lstm_sizes
        self.lstm1 = nn.LSTM(n_inputs, l1, batch_first=True)
        self.lstm2 = nn.LSTM(l1, l2, batch_first=True)
        self.lstm3 = nn.LSTM(l2, l3, batch_first=True)
        # Each hidden Dense layer: Dropout (regularization) -> Linear -> ReLU.
        # This keeps the layer order (and saved weight names) of legacy models.
        layers, width = [], l3
        for size in self.dense_sizes:
            layers += [nn.Dropout(0.3), nn.Linear(width, size), nn.ReLU()]
            width = size
        # Output classes (softmax is applied by the loss / in predict)
        layers.append(nn.Linear(width, n_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x, lengths):
        x, lengths = prepare_frames(x, lengths, **self.preparation())
        x = (x - self.feature_mean) / self.feature_std
        if self.feature_index is not None:
            x = x.index_select(-1, self.feature_index)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm1(packed)
        packed, _ = self.lstm2(self._drop(packed))
        _, (h_n, _) = self.lstm3(self._drop(packed))
        return self.head(h_n[-1])  # hidden state at each video's last real frame

    def preparation(self):
        """The prepare_frames options this model was built with."""
        return {name: getattr(self, name) for name in PREPARATION_OPTIONS}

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
    if checkpoint.get('bidirectional'):
        raise SystemExit(f'{model_path} is a bidirectional model, which is no longer supported. '
                         f'Use a model trained after bidirectional was removed.')
    model = SignLSTM(checkpoint['n_features'], len(checkpoint['actions']),
                     lstm_sizes=checkpoint.get('lstm_sizes', LEGACY_LSTM_SIZES),
                     dense_sizes=checkpoint.get('dense_sizes', LEGACY_DENSE_SIZES),
                     # Models saved before feature sets existed use every column
                     feature_index=checkpoint.get('feature_index'),
                     # Models saved before body normalization existed use image positions
                     body_norm=checkpoint.get('body_norm', False),
                     hand_norm=checkpoint.get('hand_norm', False),
                     velocity=checkpoint.get('velocity', False),
                     fill_hands=checkpoint.get('fill_hands', False),
                     trim_rest=checkpoint.get('trim_rest', False),
                     hand_face=checkpoint.get('hand_face', False),
                     visibility_mask=checkpoint.get('visibility_mask', False),
                     found_flags=checkpoint.get('found_flags', False),
                     dominant_hand=checkpoint.get('dominant_hand', False),
                     smooth=checkpoint.get('smooth', False),
                     level_shoulders=checkpoint.get('level_shoulders', False),
                     finger_angles=checkpoint.get('finger_angles', False)).to(DEVICE)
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