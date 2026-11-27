import cv2
import numpy as np
import os
import re
from pathlib import Path
from matplotlib import pyplot as plt
import time
import mediapipe as mp
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical, pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Masking
from tensorflow.keras.callbacks import TensorBoard, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.models import load_model
from asl_data.utils import MediaPipeUtilities as mpfs
from dotenv import load_dotenv
from datetime import datetime
from asl_data.utils.StopAtAccuracy import StopAtAccuracy
import random

VIDEO_NAME = re.compile(r'(?P<word>.+)_(?P<n>\d+)\.mp4')
ACTIONS_FILE = 'actions.txt'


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

def Train():
    print('Training----------------')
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

    # Videos have different frame counts. Pad the shorter ones with zero frames
    # up to the longest; the Masking layer makes the LSTMs ignore that padding.
    X = pad_sequences(sequences, padding='post', dtype='float32', value=0.0)
    y = to_categorical(labels, num_classes=len(actions)).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, stratify=labels)

    log_dir = os.path.join('Logs')
    tb_callback = TensorBoard(log_dir=log_dir)
    checkpoint_callback = ModelCheckpoint(filepath=f'best_model_{get_timestamp()}.h5', save_best_only=True, monitor='categorical_accuracy', mode='max', verbose=1)
    stop_at_accuracy = StopAtAccuracy(target_accuracy=0.95)
    reduce_lr = ReduceLROnPlateau(monitor='categorical_accuracy', factor=0.2, patience=5, min_lr=0.0001)

    model = Sequential()
    # None = any number of frames, so each video keeps its own length
    model.add(Input(shape=(None, X.shape[2])))
    model.add(Masking(mask_value=0.0))
    model.add(LSTM(64, return_sequences=True, activation='relu'))
    model.add(LSTM(128, return_sequences=True, activation='relu'))
    model.add(LSTM(64, return_sequences=False, activation='relu'))

    # Dropout for regularization
    model.add(Dropout(0.3))

    # Larger Dense layers for handling more complex patterns
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(actions.shape[0], activation='softmax'))  # output classes

    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

    model.fit(X_train, y_train, epochs=4000, callbacks=[tb_callback, checkpoint_callback, stop_at_accuracy, reduce_lr])
    print('Done---------------------------')
    print('Test---------------------------')
    yhat = model.predict(X_test)
    ytrue = np.argmax(y_test, axis=1).tolist()
    yhat = np.argmax(yhat, axis=1).tolist()
    print('Predict:', yhat)
    print('True:', ytrue)
    
def Real_Time():
    print('ReaL time detecting---------------------------')
    # 1. New detection variables
    sequence = []
    threshold = 0.8
    load_dotenv()
    actions = load_actions(os.getenv('DATA_PATH'))  # same list the model was trained with
    model = load_model('best_model_20241118_102155.h5')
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
                        res = model.predict(np.expand_dims(sequence, axis=0))[0]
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