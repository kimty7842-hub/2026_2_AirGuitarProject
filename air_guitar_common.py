"""에어기타 프로젝트 공통 설정 및 특징 추출 함수."""
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CSV_PATH = DATASET_DIR / "left_hand_chords_v2.csv"
SVM_MODEL_PATH = DATASET_DIR / "air_guitar_svm_v2.pkl"
HAND_MODEL_PATH = DATASET_DIR / "hand_landmarker.task"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CAMERA_INDEX = 0
TARGET_HAND = "Left"  # None=검출된 첫 번째 손, "Left" 또는 "Right"
SWAP_HANDEDNESS = True  # 실제 오른손을 Left로 표시하는 환경이면 True 유지
CHORD_LABELS = {
    "1": "C",
    "2": "D",
    "3": "Em",
    "4": "F",
    "5": "G",
    "6": "Am7",
    "7": "Bm",
}


def correct_handedness(category_name):
    """MediaPipe 손 라벨을 실제 사용자 기준 좌/우 라벨로 보정."""
    if not SWAP_HANDEDNESS:
        return category_name
    return {"Left": "Right", "Right": "Left"}.get(category_name, category_name)


FINGER_TIPS = {
    "thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20
}
TIP_PAIRS = [
    ("thumb", "index"), ("thumb", "middle"), ("thumb", "ring"),
    ("thumb", "pinky"), ("index", "middle"), ("index", "ring"),
    ("index", "pinky"), ("middle", "ring"), ("middle", "pinky"),
    ("ring", "pinky"),
]
FINGER_ANGLE_JOINTS = {
    "thumb": [(1, 2, 3), (2, 3, 4)],
    "index": [(0, 5, 6), (5, 6, 7), (6, 7, 8)],
    "middle": [(0, 9, 10), (9, 10, 11), (10, 11, 12)],
    "ring": [(0, 13, 14), (13, 14, 15), (14, 15, 16)],
    "pinky": [(0, 17, 18), (17, 18, 19), (18, 19, 20)],
}
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

FEATURE_COLUMNS = []
for _i in range(21):
    FEATURE_COLUMNS.extend([f"norm_{_i}_x", f"norm_{_i}_y", f"norm_{_i}_z"])
for _a, _b in TIP_PAIRS:
    FEATURE_COLUMNS.append(f"distance_{_a}_{_b}")
for _finger, _joints in FINGER_ANGLE_JOINTS.items():
    for _j in range(len(_joints)):
        FEATURE_COLUMNS.append(f"{_finger}_angle_{_j + 1}")
for _finger in FINGER_ANGLE_JOINTS:
    FEATURE_COLUMNS.append(f"{_finger}_bend")

CSV_COLUMNS = [
    "session_id", "frame_id", "timestamp_ms", "label",
    "handedness", "handedness_score"
] + FEATURE_COLUMNS


def normalize_hand_coordinates(landmarks, image_width, image_height):
    """수집과 실시간 예측에서 공통으로 사용하는 손 좌표 정규화."""
    if len(landmarks) != 21:
        return None

    # x/y의 픽셀 종횡비 차이를 보정하고 z도 x 픽셀 스케일에 맞춘다.
    points = np.asarray(
        [[lm.x * image_width, lm.y * image_height, lm.z * image_width]
         for lm in landmarks],
        dtype=np.float32,
    )
    relative = points - points[0]
    scale = np.linalg.norm(relative[9])
    if not np.isfinite(scale) or scale < 1e-6:
        return None
    relative = relative / scale

    y_axis = relative[9].copy()
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 1e-6:
        return None
    y_axis /= y_norm

    x_axis = relative[17] - relative[5]
    x_axis -= np.dot(x_axis, y_axis) * y_axis
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        return None
    x_axis /= x_norm

    z_axis = np.cross(x_axis, y_axis)
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-6:
        return None
    z_axis /= z_norm

    rotation = np.column_stack((x_axis, y_axis, z_axis))
    normalized = relative @ rotation
    return normalized if np.all(np.isfinite(normalized)) else None


def calculate_angle(a, b, c):
    ba = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    bc = np.asarray(c, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator < 1e-8:
        return np.nan
    cosine = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def extract_hand_features(landmarks, image_width, image_height):
    """92개 특징을 공통 순서로 반환. 실패하면 None."""
    normalized = normalize_hand_coordinates(landmarks, image_width, image_height)
    if normalized is None:
        return None

    data = {}
    for i in range(21):
        data[f"norm_{i}_x"] = float(normalized[i, 0])
        data[f"norm_{i}_y"] = float(normalized[i, 1])
        data[f"norm_{i}_z"] = float(normalized[i, 2])

    for finger_a, finger_b in TIP_PAIRS:
        a, b = FINGER_TIPS[finger_a], FINGER_TIPS[finger_b]
        data[f"distance_{finger_a}_{finger_b}"] = float(
            np.linalg.norm(normalized[a] - normalized[b])
        )

    for finger, joints in FINGER_ANGLE_JOINTS.items():
        angles = []
        for j, (a, b, c) in enumerate(joints, start=1):
            angle = calculate_angle(normalized[a], normalized[b], normalized[c])
            data[f"{finger}_angle_{j}"] = angle
            angles.append(angle)
        valid = [v for v in angles if np.isfinite(v)]
        if not valid:
            return None
        data[f"{finger}_bend"] = float(np.mean([180.0 - v for v in valid]))

    values = np.asarray([data[c] for c in FEATURE_COLUMNS], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        return None
    return data


def draw_hand(frame, landmarks, cv2):
    height, width = frame.shape[:2]
    points = []
    for lm in landmarks:
        point = (int(lm.x * width), int(lm.y * height))
        points.append(point)
        cv2.circle(frame, point, 4, (0, 255, 0), -1)
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (255, 150, 0), 2)
