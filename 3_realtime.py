"""3단계: 저장된 SVM 모델을 이용해 웹캠에서 코드를 실시간 인식합니다."""
import pickle
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from air_guitar_common import (
    DATASET_DIR, HAND_MODEL_PATH, HAND_MODEL_URL, SVM_MODEL_PATH,
    CAMERA_INDEX, TARGET_HAND, FEATURE_COLUMNS,
    extract_hand_features, draw_hand, correct_handedness,
)

SMOOTHING_FRAMES = 5
CONFIDENCE_THRESHOLD = 0.30
MIN_HAND_DETECTION = 0.5
MIN_HAND_PRESENCE = 0.5
MIN_HAND_TRACKING = 0.5


def load_svm_model():
    if not SVM_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"SVM 모델이 없습니다: {SVM_MODEL_PATH}\n먼저 2_train_model.py를 실행하세요."
        )
    with SVM_MODEL_PATH.open("rb") as f:
        saved = pickle.load(f)

    required = {"model", "feature_columns", "class_names"}
    if not required.issubset(saved):
        raise ValueError("모델 파일 형식이 올바르지 않습니다. 2_train_model.py로 다시 학습하세요.")
    if list(saved["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("학습 모델의 특징 구조가 현재 공통 코드와 다릅니다. 모델을 다시 학습하세요.")
    if not hasattr(saved["model"], "predict_proba"):
        raise ValueError("저장된 분류 모델이 predict_proba를 지원하지 않습니다.")
    return saved["model"], list(saved["class_names"])


def ensure_hand_model():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if not HAND_MODEL_PATH.exists():
        print("MediaPipe 손 인식 모델 다운로드 중...")
        import urllib.request
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.65, thickness=2):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_predictions(frame, probabilities, class_names):
    best_index = int(np.argmax(probabilities))
    best_name = str(class_names[best_index])
    best_score = float(probabilities[best_index])
    height, width = frame.shape[:2]
    x = max(10, width - 320)
    cv2.rectangle(frame, (x - 12, 15), (width - 10, 190), (35, 35, 35), -1)
    draw_text(frame, "AIR GUITAR", (x, 42), (0, 255, 255), .8, 2)

    if best_score >= CONFIDENCE_THRESHOLD:
        result_text, result_color = best_name, (0, 255, 0)
    else:
        result_text, result_color = "UNKNOWN", (0, 0, 255)

    draw_text(frame, f"CHORD: {result_text}", (x, 82), result_color, .75, 2)
    draw_text(frame, f"CONFIDENCE: {best_score * 100:.1f}%", (x, 115), (0, 255, 255), .6, 2)

    top = np.argsort(probabilities)[::-1][:3]
    for rank, idx in enumerate(top):
        draw_text(frame, f"{class_names[idx]}: {probabilities[idx] * 100:.1f}%",
                  (x, 145 + rank * 22), (230, 230, 230), .48, 1)


def run_realtime():
    model, class_names = load_svm_model()
    ensure_hand_model()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MIN_HAND_DETECTION,
        min_hand_presence_confidence=MIN_HAND_PRESENCE,
        min_tracking_confidence=MIN_HAND_TRACKING,
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("웹캠을 열 수 없습니다. CAMERA_INDEX를 확인하세요.")

    history = deque(maxlen=SMOOTHING_FRAMES)
    start_time = time.perf_counter()
    last_timestamp = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            print("실시간 인식 시작: Q 키로 종료")
            print("대상 손:", TARGET_HAND or "검출된 첫 번째 손")
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("카메라 프레임을 읽지 못했습니다.")
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.perf_counter() - start_time) * 1000)
                timestamp_ms = max(timestamp_ms, last_timestamp + 1)
                last_timestamp = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                selected = None
                for idx, hand in enumerate(result.hand_landmarks):
                    handedness = correct_handedness(
                        result.handedness[idx][0].category_name
                    )
                    if TARGET_HAND is None or handedness == TARGET_HAND:
                        selected = hand
                        break

                if selected is None:
                    history.clear()
                    draw_text(frame, "TARGET HAND NOT DETECTED", (25, 45), (0, 0, 255), .7, 2)
                else:
                    draw_hand(frame, selected, cv2)
                    feature_dict = extract_hand_features(selected, width, height)
                    if feature_dict is None:
                        history.clear()
                        draw_text(frame, "INVALID HAND FEATURES", (25, 45), (0, 0, 255), .7, 2)
                    else:
                        feature_row = np.asarray(
                            [[feature_dict[col] for col in FEATURE_COLUMNS]],
                            dtype=np.float32,
                        )
                        probabilities = model.predict_proba(feature_row)[0]
                        history.append(probabilities)
                        smoothed = np.mean(np.stack(history), axis=0)
                        draw_predictions(frame, smoothed, class_names)

                cv2.imshow("Air Guitar - Realtime Recognition", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("웹캠 종료")


if __name__ == "__main__":
    run_realtime()
