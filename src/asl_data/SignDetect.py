import cv2
import numpy as np
import os
import re
from pathlib import Path
from matplotlib import pyplot as plt
import time
import mediapipe as mp
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.tensorboard import SummaryWriter
from asl_data.utils import MediaPipeUtilities as mpfs
from dotenv import load_dotenv
from datetime import datetime
from asl_data.utils.StopAtAccuracy import StopAtAccuracy
import random

VIDEO_NAME = re.compile(r'(?P<word>.+)_(?P<n>\d+)\.mp4')
ACTIONS_FILE = 'actions.txt'
# Train and predict on the GPU when there is one
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_timestamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def list_videos(video_path):
    """Return [(WORD, n, path), ...] for every video_path/WORD_n.mp4, sorted by word then n."""
    videos = []
    for p in Path(video_path).glob('*.mp4'):
        m = VIDEO_NAME.fullmatch(p.name)  # NO_BIG_DEAL_1.mp4 -> word NO_BIG_DEAL, not NO
        if m:
            videos.append((m.group('word'), int(m.group('n')), p))
    return sorted(videos)

def replace_with_retry(src, dst, attempts=10):
    """os.replace, retrying while Windows briefly locks a new file.

    Antivirus, the search indexer or the editor's file watcher can hold a
    just-written file open for a moment, which makes the rename fail with
    "Access is denied".
    """
    for attempt in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(0.5 * attempt)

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
    videos become the action list, saved to DATA_PATH/actions.txt for Train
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

def load_sequences(data_path, actions):
    """Load every DATA_PATH/WORD/n.npy record. Each keeps its own number of frames."""
    label_map = {label:num for num, label in enumerate(actions)}
    sequences, labels = [], []
    for action in actions:
        action_dir = os.path.join(data_path, action)
        if not os.path.isdir(action_dir):
            print(f'  warning: no collected data for {action}')
            continue
        for p in sorted(Path(action_dir).glob('*.npy'), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            if p.stem.isdigit():  # skip leftover *.tmp.npy files
                sequences.append(np.load(p))
                labels.append(label_map[action])
    return sequences, labels

class SignLSTM(nn.Module):
    """LSTM 64 -> 128 -> 64, then Dense 64 -> 32 -> one output per action.

    Takes a padded batch plus each sequence's real frame count. Packing the
    batch makes the LSTMs skip the padding, so every video keeps its own length.

    Inputs are standardized with the training data's per-feature mean and std
    (set by Train, saved with the model). Without this the raw keypoints differ
    too little between words for the LSTM to learn.
    """
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.register_buffer('feature_mean', torch.zeros(n_features))
        self.register_buffer('feature_std', torch.ones(n_features))
        self.lstm1 = nn.LSTM(n_features, 64, batch_first=True)
        self.lstm2 = nn.LSTM(64, 128, batch_first=True)
        self.lstm3 = nn.LSTM(128, 64, batch_first=True)
        self.head = nn.Sequential(
            # Dropout for regularization
            nn.Dropout(0.3),
            # Larger Dense layers for handling more complex patterns
            nn.Linear(64, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, n_classes),  # output classes (softmax is applied by the loss / in predict)
        )

    def forward(self, x, lengths):
        x = (x - self.feature_mean) / self.feature_std
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm1(packed)
        packed, _ = self.lstm2(packed)
        _, (h_n, _) = self.lstm3(packed)
        return self.head(h_n[-1])  # hidden state at each video's last real frame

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
    """Load a model saved by Train (default: newest best_model_*.pt). Returns (model, actions)."""
    if model_path is None:
        saved = sorted(Path('.').glob('best_model_*.pt'))
        if not saved:
            raise SystemExit('No best_model_*.pt found. Run Train() first.')
        model_path = saved[-1]
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model = SignLSTM(checkpoint['n_features'], len(checkpoint['actions'])).to(DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print(f'Loaded {model_path}')
    return model, np.array(checkpoint['actions'])

def Train(epochs=4000, batch_size=32):
    print('Training----------------')
    print(f'Device: {DEVICE}')
    load_dotenv()
    # Path for exported data, numpy arrays
    data_path = os.getenv('DATA_PATH')
    print(f'Data path:  {os.path.abspath(data_path)}')
    actions = load_actions(data_path)
    print(f'Actions ({len(actions)}): {list(actions)}')
    sequences, labels = load_sequences(data_path, actions)
    if not sequences:
        raise SystemExit(f'No sequences found in {data_path}. Run CollectData() first.')
    lengths = [len(s) for s in sequences]
    print(f'{len(sequences)} sequences, frames per sequence: min {min(lengths)}, max {max(lengths)}, mean {np.mean(lengths):.0f}')

    # Videos have different frame counts; each batch is padded to its longest
    # video and the model skips the padding (see SignLSTM.forward)
    X_train, X_test, y_train, y_test = train_test_split(sequences, labels, test_size=0.05, stratify=labels)
    n_features = X_train[0].shape[1]

    model = SignLSTM(n_features, len(actions)).to(DEVICE)
    # Standardize inputs using the training frames only (test videos stay unseen)
    train_frames = np.concatenate(X_train)
    model.feature_mean.copy_(torch.from_numpy(train_frames.mean(axis=0)))
    model.feature_std.copy_(torch.from_numpy(train_frames.std(axis=0) + 1e-6))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    # Lower the learning rate when accuracy stops improving
    reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=5, min_lr=0.0001)
    stop_at_accuracy = StopAtAccuracy(target_accuracy=0.95)
    model_path = f'best_model_{get_timestamp()}.pt'
    # TensorBoard log, one folder per run. View with: uv run tensorboard --logdir Logs
    log_dir = os.path.join('Logs', get_timestamp())
    writer = SummaryWriter(log_dir)
    print(f'TensorBoard log: {os.path.abspath(log_dir)}')
    best_accuracy = -1.0
    y_train_t = torch.tensor(y_train)

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_train)).tolist()
        total_loss, correct = 0.0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            x, batch_lengths = make_batch([X_train[i] for i in idx])
            y = y_train_t[idx].to(DEVICE)
            logits = model(x.to(DEVICE), batch_lengths)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(dim=1) == y).sum().item()
        accuracy = correct / len(X_train)
        reduce_lr.step(accuracy)
        print(f'Epoch {epoch}: loss {total_loss / len(X_train):.4f}  categorical_accuracy {accuracy:.4f}  lr {optimizer.param_groups[0]["lr"]:g}')
        writer.add_scalar('loss', total_loss / len(X_train), epoch)
        writer.add_scalar('categorical_accuracy', accuracy, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # Save the model whenever accuracy improves
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({'model_state': model.state_dict(), 'actions': [str(a) for a in actions], 'n_features': n_features}, model_path)
            print(f'  categorical_accuracy improved to {accuracy:.4f}, saved {model_path}')
        if stop_at_accuracy.should_stop(accuracy):
            break
    writer.close()

    print('Done---------------------------')
    print('Test---------------------------')
    yhat = predict(model, X_test).argmax(axis=1).tolist()
    ytrue = list(y_test)
    print('Predict:', yhat, [actions[i] for i in yhat])
    print('True:   ', ytrue, [actions[i] for i in ytrue])
    print(f'Test accuracy: {np.mean(np.array(yhat) == np.array(ytrue)):.2f}')
    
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
                corrected_frame = cv2.flip(frame, 1)
                
                if ret:
                    # Make detections
                    image, results = mpfs.mediapipe_detection(corrected_frame, holistic)
                            
                    # Draw landmarks
                    mpfs.draw_styled_landmarks(image, results)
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
    Train() 

if __name__ == "__main__":
    main()