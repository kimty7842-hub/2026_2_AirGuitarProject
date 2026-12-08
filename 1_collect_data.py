"""1단계: 웹캠으로 코드별 손 모양 데이터를 수집합니다."""
import csv
import os
import time
import uuid
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from air_guitar_common import (
    DATASET_DIR, CSV_PATH, HAND_MODEL_PATH, HAND_MODEL_URL,
    CAMERA_INDEX, TARGET_HAND, CHORD_LABELS, CSV_COLUMNS,
    extract_hand_features, draw_hand, correct_handedness,
)

SAMPLE_INTERVAL = 0.10
MIN_HAND_DETECTION = 0.6
MIN_HAND_PRESENCE = 0.6
MIN_HAND_TRACKING = 0.6


def ensure_hand_model():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if not HAND_MODEL_PATH.exists():
        print("MediaPipe 손 인식 모델 다운로드 중...")
        import urllib.request
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        print("다운로드 완료:", HAND_MODEL_PATH)


def create_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MIN_HAND_DETECTION,
        min_hand_presence_confidence=MIN_HAND_PRESENCE,
        min_tracking_confidence=MIN_HAND_TRACKING,
    )
    return vision.HandLandmarker.create_from_options(options)


def open_camera():
    if os.name == "nt":
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if camera.isOpened():
            return camera
        camera.release()
    return cv2.VideoCapture(CAMERA_INDEX)


def collect_data():
    ensure_hand_model()
    file_exists = CSV_PATH.exists() and CSV_PATH.stat().st_size > 0
    session_id = str(uuid.uuid4())
    total_samples = 0
    label_counts = {name: 0 for name in CHORD_LABELS.values()}
    selected_label = None
    collecting = False
    last_sample = 0.0
    frame_id = 0
    start_time = time.perf_counter()

    camera = open_camera()
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("웹캠을 열 수 없습니다. CAMERA_INDEX를 확인하세요.")

    try:
        with CSV_PATH.open("a", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            if not file_exists:
                writer.writeheader()
                csv_file.flush()

            with create_landmarker() as landmarker:
                print("\n[데이터 수집]")
                print("1~7: 코드 선택 | S: 수집 시작/중지 | Q: 종료")
                print("저장 경로:", CSV_PATH)
                print("대상 손:", TARGET_HAND or "검출된 첫 번째 손")

                while True:
                    ok, frame = camera.read()
                    if not ok:
                        print("카메라 프레임을 읽지 못했습니다.")
                        break

                    frame_id += 1
                    frame = cv2.flip(frame, 1)
                    height, width = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp_ms = int((time.perf_counter() - start_time) * 1000)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                    chosen = None
                    chosen_label = None
                    chosen_score = 0.0
                    for idx, hand in enumerate(result.hand_landmarks):
                        handedness = result.handedness[idx][0]
                        corrected_label = correct_handedness(handedness.category_name)
                        if TARGET_HAND is not None and corrected_label != TARGET_HAND:
                            continue
                        chosen = hand
                        chosen_label = corrected_label
                        chosen_score = float(handedness.score)
                        break

                    if chosen is not None:
                        draw_hand(frame, chosen, cv2)
                        now = time.perf_counter()
                        if collecting and selected_label and now - last_sample >= SAMPLE_INTERVAL:
                            features = extract_hand_features(chosen, width, height)
                            if features is not None:
                                row = {
                                    "session_id": session_id,
                                    "frame_id": frame_id,
                                    "timestamp_ms": timestamp_ms,
                                    "label": selected_label,
                                    "handedness": chosen_label,
                                    "handedness_score": chosen_score,
                                }
                                row.update(features)
                                writer.writerow(row)
                                csv_file.flush()
                                total_samples += 1
                                label_counts[selected_label] += 1
                                last_sample = now

                    label_text = f"Selected chord: {selected_label or 'None'}"
                    status = "COLLECTING" if collecting else "PAUSED"
                    hand_text = f"HAND: {chosen_label}" if chosen is not None else "HAND NOT DETECTED"
                    cv2.putText(frame, label_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)
                    cv2.putText(frame, f"Status: {status}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, .65,
                                (0,0,255) if collecting else (220,220,220), 2)
                    cv2.putText(frame, hand_text, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 2)
                    cv2.putText(frame, f"Samples: {total_samples}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,0), 2)
                    cv2.putText(frame, "1-7: Label | S: Start/Stop | Q: Quit",
                                (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
                    cv2.imshow("Air Guitar - Data Collection", frame)

                    key = cv2.waitKey(1) & 0xFF
                    char = chr(key).lower() if key < 128 else ""
                    if char in CHORD_LABELS:
                        selected_label = CHORD_LABELS[char]
                        collecting = False
                        print("선택한 코드:", selected_label)
                    elif char == "s":
                        if selected_label is None:
                            print("먼저 1~7 키로 코드를 선택하세요.")
                        else:
                            collecting = not collecting
                            print("수집 시작" if collecting else "수집 중지", "-", selected_label)
                    elif char == "q":
                        break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"수집 종료: {total_samples}개")
    print("CSV:", CSV_PATH)
    print("이번 세션 코드별 수집량:", label_counts)


if __name__ == "__main__":
    collect_data()
