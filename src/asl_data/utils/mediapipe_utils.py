import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic # Holistic model
mp_drawing = mp.solutions.drawing_utils # Drawing utilities

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # COLOR CONVERSION BGR 2 RGB
    image.flags.writeable = False                  # Image is no longer writeable
    results = model.process(image)                 # Make prediction
    image.flags.writeable = True                   # Image is now writeable 
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # COLOR COVERSION RGB 2 BGR
    return image, results

def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS) # Draw face connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS) # Draw pose connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # Draw right hand connections
    
    
def draw_styled_landmarks(image, results):
    # Draw face connections
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS, 
                             mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1), 
                             mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
                             ) 
    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
                             ) 
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
                             ) 
    # Draw right hand connections  
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                             ) 
    
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

# Column layout of one extract_keypoints() frame (1662 numbers):
#   pose  33 points x (x, y, z, visibility)  columns    0-131
#   face 468 points x (x, y, z)              columns  132-1535
#   left hand  21 points x (x, y, z)         columns 1536-1598
#   right hand 21 points x (x, y, z)         columns 1599-1661
POSE_POINTS, POSE_VALUES = 33, 4
FACE_POINTS, HAND_POINTS, XYZ = 468, 21, 3
POSE_START = 0
FACE_START = POSE_START + POSE_POINTS * POSE_VALUES
LEFT_HAND_START = FACE_START + FACE_POINTS * XYZ
RIGHT_HAND_START = LEFT_HAND_START + HAND_POINTS * XYZ
N_KEYPOINT_VALUES = RIGHT_HAND_START + HAND_POINTS * XYZ  # 1662

# Pose points 0-22 are the head, shoulders, arms and hands; 23-32 are the hips
# and legs, which signing does not use (and are often out of frame)
UPPER_BODY_POSE_POINTS = range(23)


def _face_points(*connection_sets):
    """Face mesh point numbers used by MediaPipe's FACEMESH_* connection sets."""
    fm = mp.solutions.face_mesh_connections
    return sorted({p for name in connection_sets for edge in getattr(fm, name) for p in edge})


# Named input feature sets for the sign model. The full face mesh is 1404 of
# the 1662 numbers, most of it cheeks and forehead that carry little about the
# sign but make it easy for the model to memorize individual signers.
FEATURE_SETS = {
    'all': None,
    'hands_pose': (),
    'hands_pose_lips': ('FACEMESH_LIPS',),
    'hands_pose_face': ('FACEMESH_LIPS', 'FACEMESH_LEFT_EYE', 'FACEMESH_RIGHT_EYE',
                        'FACEMESH_LEFT_EYEBROW', 'FACEMESH_RIGHT_EYEBROW', 'FACEMESH_NOSE'),
}


def feature_indices(name):
    """Sorted frame columns kept by feature set `name` (see FEATURE_SETS):
    both hands, the upper-body pose, and the named face regions.
    'all' keeps every column."""
    if name not in FEATURE_SETS:
        raise ValueError(f'unknown feature set {name!r}; choose from {", ".join(FEATURE_SETS)}')
    face_regions = FEATURE_SETS[name]
    if face_regions is None:
        return list(range(N_KEYPOINT_VALUES))
    columns = [POSE_START + p * POSE_VALUES + v for p in UPPER_BODY_POSE_POINTS for v in range(POSE_VALUES)]
    columns += [FACE_START + p * XYZ + v for p in _face_points(*face_regions) for v in range(XYZ)]
    columns += range(LEFT_HAND_START, N_KEYPOINT_VALUES)  # both hands
    return sorted(columns)
