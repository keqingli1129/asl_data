"""Show the camera two ways side by side, with your RIGHT hand marked.

Left panel:  ORIGINAL - the frame as the camera sends it. This is what
             MediaPipe and the model get (and how ASL Citizen was filmed).
Right panel: MIRROR   - the same frame flipped, like Real_Time's preview
             and a bathroom mirror.

Raise your right hand. Press q to quit. Run with: uv run asl-mirror-demo
"""
import cv2
import numpy as np

from asl_data.utils import mediapipe_utils as mpfs

GREEN, YELLOW, WHITE, BLACK = (0, 220, 0), (0, 220, 255), (255, 255, 255), (0, 0, 0)


def label(image, text, org, color, scale=0.9, thickness=2):
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def mark_right_hand(image, results, mirrored):
    """Box and label the person's right hand (MediaPipe's right_hand_landmarks,
    the hand at pose wrist 16). Returns 'left'/'right' half it is in, or None."""
    hand = results.right_hand_landmarks
    if hand is None:
        return None
    h, w = image.shape[:2]
    xs = np.array([p.x for p in hand.landmark])
    ys = np.array([p.y for p in hand.landmark])
    if mirrored:
        xs = 1 - xs
    x0, x1 = int(xs.min() * w) - 15, int(xs.max() * w) + 15
    y0, y1 = int(ys.min() * h) - 15, int(ys.max() * h) + 15
    cv2.rectangle(image, (x0, y0), (x1, y1), GREEN, 3)
    label(image, 'YOUR RIGHT HAND', (max(x0, 5), max(y0 - 10, 25)), GREEN, 0.7)
    return 'LEFT' if xs.mean() < 0.5 else 'RIGHT'


def main():
    cap = cv2.VideoCapture(0)
    cv2.namedWindow('Original vs mirror', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Original vs mirror', 1400, 560)
    with mpfs.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            original, results = mpfs.mediapipe_detection(frame, holistic)
            original = original.copy()
            mirror = cv2.flip(original, 1)
            side_o = mark_right_hand(original, results, mirrored=False)
            side_m = mark_right_hand(mirror, results, mirrored=True)
            for image, title, sub, side in (
                    (original, 'ORIGINAL (camera / model sees)', 'like a friend facing you', side_o),
                    (mirror, 'MIRROR (Real_Time preview)', 'like a bathroom mirror', side_m)):
                h, w = image.shape[:2]
                cv2.line(image, (w // 2, 0), (w // 2, h), WHITE, 1)
                label(image, title, (10, 30), YELLOW)
                label(image, sub, (10, 60), WHITE, 0.6, 1)
                text = (f'right hand is on the image {side}' if side
                        else 'raise your right hand')
                label(image, text, (10, h - 15), GREEN if side else WHITE, 0.8)
            cv2.imshow('Original vs mirror', np.hstack([original, mirror]))
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
