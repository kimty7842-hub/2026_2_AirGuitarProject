"""에어기타 실시간 엔진: 손 인식 -> 코드 분류(SVM) -> 스트로크 감지 -> 기타 소리.

- 코드 손(TARGET_HAND, 기본 왼손): 1~2단계에서 학습한 SVM 으로 코드(C, D, Em, ...) 인식
- 스트로크 손(반대쪽 손): 손바닥이 위/아래로 빠르게 움직이면 업/다운 스트로크
- 스트로크가 감지되면 인식 중인 코드를 그 방향으로 연주한다.
Streamlit(streamlit-webrtc)의 video processor 로 동작한다.
"""
from __future__ import annotations

import pickle
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from air_guitar_common import (
    DATASET_DIR, HAND_MODEL_PATH, HAND_MODEL_URL, SVM_MODEL_PATH,
    TARGET_HAND, FEATURE_COLUMNS, extract_hand_features, draw_hand,
    correct_handedness,
)
from guitar_audio import CHORDS, DEFAULT_TONE

SMOOTHING_FRAMES = 5
PALM_IDS = (0, 5, 9, 13, 17)


# ----------------------------------------------------------------------------
# 설정 / 모델 로딩
# ----------------------------------------------------------------------------
@dataclass
class EngineSettings:
    """UI 에서 바꾸고 프로세서가 매 프레임 읽는 설정."""
    enabled: bool = False                 # '연주' 버튼: 켜져 있어야 소리가 난다
    input_mode: str = "auto"              # auto(SVM, 없으면 수동) | svm | manual
    manual_chord: str = "G"
    confidence_threshold: float = 0.30    # 3_realtime.py 와 동일한 기본값
    strum_sensitivity: float = 3.5        # 손 길이/초. 낮을수록 민감
    strum_mode: str = "both"              # both | down
    output: str = "auto"                  # auto | pc | browser | off
    tone: str = DEFAULT_TONE
    volume: float = 0.8
    show_landmarks: bool = True


def ensure_hand_model():
    """MediaPipe 손 인식 모델(.task)이 없으면 다운로드."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if not HAND_MODEL_PATH.exists():
        import urllib.request
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
    return HAND_MODEL_PATH


_MODEL_CACHE: dict = {}


def _probe(model) -> None:
    """저장된 모델이 지금 환경에서 실제로 예측 가능한지 점검 (버전 불일치 조기 발견)."""
    model.predict_proba(np.zeros((1, len(FEATURE_COLUMNS)), dtype=np.float32))


def _retrain_from_csv():
    """수집 CSV 로 지금 환경의 scikit-learn 에 맞게 다시 학습해 저장한다."""
    import importlib.util
    import sys
    from pathlib import Path

    mod = sys.modules.get("train_model_step2")
    if mod is None:
        path = Path(__file__).resolve().parent / "2_train_model.py"
        spec = importlib.util.spec_from_file_location("train_model_step2", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["train_model_step2"] = mod
        spec.loader.exec_module(mod)
    df = mod.load_dataset()
    X, y = df[FEATURE_COLUMNS], df["label"].astype(str)
    model = mod.create_model()
    model.fit(X, y)
    class_names = [str(c) for c in model.named_steps["classifier"].classes_]
    import sklearn
    saved = {"model": model, "feature_columns": FEATURE_COLUMNS, "class_names": class_names,
             "model_version": 1, "feature_count": len(FEATURE_COLUMNS),
             "sklearn_version": sklearn.__version__}
    with SVM_MODEL_PATH.open("wb") as f:
        pickle.dump(saved, f, protocol=pickle.HIGHEST_PROTOCOL)
    return model, class_names


def load_svm_model():
    """(model, class_names) 또는 (None, 오류메시지). 결과는 파일 수정시각 기준으로 캐시."""
    mtime = SVM_MODEL_PATH.stat().st_mtime if SVM_MODEL_PATH.exists() else None
    if _MODEL_CACHE.get("mtime", object()) == mtime and "result" in _MODEL_CACHE:
        return _MODEL_CACHE["result"]
    result = _load_svm_model_uncached()
    new_mtime = SVM_MODEL_PATH.stat().st_mtime if SVM_MODEL_PATH.exists() else None
    _MODEL_CACHE.update(mtime=new_mtime, result=result)
    return result


def _load_svm_model_uncached():
    if not SVM_MODEL_PATH.exists():
        return None, f"학습된 모델이 없습니다: {SVM_MODEL_PATH.name} (2_train_model.py 실행 필요)"
    problem = None
    try:
        with SVM_MODEL_PATH.open("rb") as f:
            saved = pickle.load(f)
        if list(saved["feature_columns"]) != FEATURE_COLUMNS:
            problem = "모델의 특징 구조가 현재 코드와 다릅니다."
        elif not hasattr(saved["model"], "predict_proba"):
            problem = "모델이 predict_proba 를 지원하지 않습니다."
        else:
            _probe(saved["model"])
            return (saved["model"], [str(c) for c in saved["class_names"]]), None
    except Exception as exc:        # 예: scikit-learn 버전이 달라 'SimpleImputer ... _fill_dtype'
        problem = f"저장된 모델을 쓸 수 없습니다 ({type(exc).__name__}: {exc})"

    # 자동 복구: 같은 CSV 로 지금 환경에서 재학습
    try:
        model, names = _retrain_from_csv()
        _probe(model)
        return (model, names), None
    except Exception as exc:
        return None, (f"{problem} 자동 재학습도 실패: {type(exc).__name__}: {exc} "
                      f"→ 2_train_model.py 를 다시 실행하세요.")


# ----------------------------------------------------------------------------
# 스트로크 감지 (순수 파이썬 — 단독 테스트 가능)
# ----------------------------------------------------------------------------
class StrumDetector:
    """손바닥 수직 속도(손 길이/초)로 다운/업 스트로크를 판정한다.

    같은 방향이 연속으로 오탐되지 않도록, 한 번 발동하면 속도가 충분히 줄어들
    때까지(재장전) 같은 방향을 다시 받지 않는다. 방향 무관 최소 간격도 둔다.
    """

    def __init__(self, min_interval: float = 0.16, smooth: float = 0.55):
        self.min_interval = min_interval
        self.smooth = smooth
        self.reset()

    def reset(self):
        self._prev = None            # (y, t)
        self.velocity = 0.0
        self._armed = {"down": True, "up": True}
        self._last_fire = -1e9

    def update(self, y: float, hand_len: float, t: float, threshold: float, allow_up: bool = True):
        """y: 손바닥 y(픽셀, 아래쪽이 +), hand_len: 손 길이(픽셀). 'down'|'up'|None 반환."""
        if self._prev is None or hand_len < 1e-6:
            self._prev = (y, t)
            return None
        py, pt = self._prev
        dt = t - pt
        self._prev = (y, t)
        if dt <= 1e-4 or dt > 0.5:       # 프레임이 너무 멀면 속도 의미 없음
            self.velocity = 0.0
            return None
        raw = (y - py) / dt / hand_len
        self.velocity = self.smooth * raw + (1.0 - self.smooth) * self.velocity
        v = self.velocity

        # 재장전: 속도가 임계값의 40% 아래로 내려오면 그 방향을 다시 받을 수 있다
        if abs(v) < threshold * 0.4:
            self._armed = {"down": True, "up": True}

        direction = None
        if v > threshold and self._armed["down"]:
            direction = "down"
        elif v < -threshold and self._armed["up"] and allow_up:
            direction = "up"
        if direction is None or (t - self._last_fire) < self.min_interval:
            return None
        self._armed[direction] = False
        self._last_fire = t
        return direction


# ----------------------------------------------------------------------------
# 비디오 프로세서
# ----------------------------------------------------------------------------
@dataclass
class SharedState:
    chord: str | None = None
    confidence: float = 0.0
    top3: list = field(default_factory=list)
    chord_hand: bool = False
    strum_hand: bool = False
    status: str = "대기 중"
    fps: float = 0.0
    strum_count: int = 0
    last_strum: dict | None = None        # {"chord","direction","time","id"}
    velocity: float = 0.0
    error: str | None = None
    mode: str = ""                         # 'SVM' | '수동'
    ood: float = 0.0                       # 학습 데이터 대비 특징 이탈도(최대 |z|)
    feat_ok: bool = True                   # 특징 추출 성공 여부


class AirGuitarProcessor(VideoProcessorBase):
    """streamlit-webrtc 가 스트림마다 하나씩 만든다. 설정/공유 객체는 팩토리로 주입."""

    def __init__(self, settings: EngineSettings, synth, player):
        self.settings = settings
        self.synth = synth
        self.player = player
        self.lock = threading.Lock()
        self.state = SharedState()
        self.events: deque = deque(maxlen=16)   # 브라우저 재생용 이벤트
        self._event_id = 0
        self._last_err_msg = ""
        self._feat_ok = True
        self._ood = 0.0
        self._last_err_t = 0.0

        self.model = None
        self.class_names: list[str] = []
        loaded, err = load_svm_model()
        self.model_error = err
        if loaded is not None:
            self.model, self.class_names = loaded

        self.history: deque = deque(maxlen=SMOOTHING_FRAMES)
        self.strum = StrumDetector()
        self._last_ts = -1
        self._start = time.perf_counter()
        self._fps_t = self._start
        self._fps_n = 0
        self.landmarker = None
        self._init_landmarker()

    # -- 초기화 --------------------------------------------------------------
    def _init_landmarker(self):
        try:
            import mediapipe as mp  # noqa: F401
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(ensure_hand_model())),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            self.state.error = (f"손 인식 모델 초기화 실패: {type(exc).__name__}: {exc} — 인터넷 연결을 확인하거나 "
                                f"hand_landmarker.task 를 {HAND_MODEL_PATH.parent.name}/ 폴더에 직접 넣어주세요.")

    # -- 외부(UI)에서 읽기 -----------------------------------------------------
    def snapshot(self) -> SharedState:
        with self.lock:
            s = self.state
            return SharedState(**{k: getattr(s, k) for k in s.__dataclass_fields__})

    def pop_event(self, after_id: int):
        """after_id 보다 새로운 가장 최근 이벤트 하나(없으면 None)."""
        with self.lock:
            for ev in reversed(self.events):
                if ev["id"] > after_id:
                    return ev
        return None

    def trigger(self, chord: str, direction: str) -> str:
        """카메라 없이도 같은 경로로 연주(테스트/수동 버튼)."""
        return self._emit(chord, direction)

    # -- 검출/분류 -------------------------------------------------------------
    def _detect(self, rgb: np.ndarray, timestamp_ms: int):
        import mediapipe as mp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def _split_hands(self, result):
        """(코드 손 landmarks, 스트로크 손 landmarks) — 없으면 None."""
        chord_hand = strum_hand = None
        hands = list(result.hand_landmarks)
        labels = [correct_handedness(result.handedness[i][0].category_name)
                  for i in range(len(hands))]
        for i, label in enumerate(labels):
            if chord_hand is None and (TARGET_HAND is None or label == TARGET_HAND):
                chord_hand = hands[i]
                chord_idx = i
                break
        for i, hand in enumerate(hands):
            if chord_hand is not None and i == chord_idx:
                continue
            strum_hand = hand
            break
        return chord_hand, strum_hand

    def _classify(self, hand, width, height):
        feats = extract_hand_features(hand, width, height)
        if feats is None:
            self.history.clear()
            self._feat_ok = False
            return None, 0.0, []
        self._feat_ok = True
        row = np.asarray([[feats[c] for c in FEATURE_COLUMNS]], dtype=np.float32)
        try:    # 학습 데이터 분포에서 얼마나 벗어났는지(표준화 후 최대 절댓값)
            z = self.model.named_steps["scaler"].transform(self.model.named_steps["imputer"].transform(row))
            self._ood = float(np.max(np.abs(z)))
        except Exception:
            self._ood = 0.0
        probs = self.model.predict_proba(row)[0]
        self.history.append(probs)
        smooth = np.mean(np.stack(self.history), axis=0)
        order = np.argsort(smooth)[::-1]
        top3 = [(self.class_names[i], float(smooth[i])) for i in order[:3]]
        best, score = top3[0]
        return best, score, top3

    # -- 소리 -----------------------------------------------------------------
    def _resolve_output(self) -> str:
        out = self.settings.output
        if out == "auto":
            return "pc" if (self.player is not None and self.player.available) else "browser"
        return out

    def _emit(self, chord: str, direction: str) -> str:
        """스트로크 한 번 처리. 반환: 어디로 보냈는지('pc'|'browser'|'off'|'unknown')."""
        if chord not in CHORDS:
            return "unknown"
        route = self._resolve_output()
        if route == "pc":
            if not self.player.play(chord, direction, self.settings.tone, self.settings.volume):
                route = "browser"
        with self.lock:
            self._event_id += 1
            ev = {"id": self._event_id, "chord": chord, "direction": direction,
                  "time": time.time(), "route": route}
            self.state.strum_count += 1
            self.state.last_strum = ev
            if route == "browser":
                self.events.append(ev)
        return route

    # -- 프레임 처리 -----------------------------------------------------------
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """어떤 예외가 나도 영상이 멈추지 않도록 감싸고, 오류는 화면에 표시한다."""
        try:
            return self._process(frame)
        except Exception as exc:
            now = time.time()
            msg = f"프레임 처리 오류: {type(exc).__name__}: {exc}"
            if msg != self._last_err_msg or now - self._last_err_t > 5:
                traceback.print_exc()             # 콘솔(터미널)에도 전체 오류를 남긴다
                self._last_err_msg, self._last_err_t = msg, now
            with self.lock:
                self.state.error = msg
                self.state.status = "오류 발생 (아래 메시지 확인)"
            self.history.clear()
            img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
            cv2.putText(img, "PROCESSING ERROR", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .8,
                        (0, 0, 255), 2, cv2.LINE_AA)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _process(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)                    # 학습 때와 같은 거울 모드
        height, width = img.shape[:2]
        now = time.perf_counter()
        cfg = self.settings

        chord_hand = strum_hand = None
        if self.landmarker is not None:
            ts = max(int((now - self._start) * 1000), self._last_ts + 1)
            self._last_ts = ts
            try:
                result = self._detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), ts)
                chord_hand, strum_hand = self._split_hands(result)
            except Exception as exc:
                self.state.error = f"손 인식 오류: {type(exc).__name__}: {exc}"

        # 1) 코드 결정 --------------------------------------------------------
        use_manual = cfg.input_mode == "manual" or (cfg.input_mode == "auto" and self.model is None)
        chord = None
        confidence = 0.0
        top3 = []
        if use_manual:
            chord, confidence = cfg.manual_chord, 1.0
        elif self.model is not None:
            if chord_hand is None:
                self.history.clear()
            else:
                best, score, top3 = self._classify(chord_hand, width, height)
                confidence = score
                if best is not None and score >= cfg.confidence_threshold:
                    chord = best

        # 2) 스트로크 ---------------------------------------------------------
        direction = None
        velocity = 0.0
        if strum_hand is not None:
            pts = np.asarray([[lm.x * width, lm.y * height] for lm in strum_hand], dtype=np.float32)
            palm_y = float(pts[list(PALM_IDS), 1].mean())
            hand_len = float(np.linalg.norm(pts[9] - pts[0]))
            direction = self.strum.update(
                palm_y, hand_len, now, cfg.strum_sensitivity,
                allow_up=(cfg.strum_mode == "both"),
            )
            velocity = self.strum.velocity
        else:
            self.strum.reset()

        route = None
        if direction is not None and chord is not None and cfg.enabled:
            route = self._emit(chord, direction)

        # 3) 상태 / 화면 ------------------------------------------------------
        self._fps_n += 1
        fps = None
        if now - self._fps_t >= 1.0:
            fps = self._fps_n / (now - self._fps_t)
            self._fps_n, self._fps_t = 0, now

        if self.state.error and self.landmarker is None:
            status = "손 인식 모델 오류"
        elif not cfg.enabled:
            status = "연주 정지 (▶ 연주를 누르세요)"
        elif chord is None and not use_manual:
            status = "코드 손을 보여주세요" if chord_hand is None else "코드 불확실"
        elif strum_hand is None:
            status = "스트로크 손을 보여주세요"
        else:
            status = "연주 중"

        with self.lock:
            st = self.state
            st.chord, st.confidence, st.top3 = chord, confidence, top3
            st.chord_hand, st.strum_hand = chord_hand is not None, strum_hand is not None
            st.status, st.velocity = status, velocity
            st.mode = "수동" if use_manual else "SVM"
            st.ood, st.feat_ok = self._ood, self._feat_ok
            if fps is not None:
                st.fps = fps

        if cfg.show_landmarks:
            if chord_hand is not None:
                draw_hand(img, chord_hand, cv2)
            if strum_hand is not None:
                draw_hand(img, strum_hand, cv2)
        self._overlay(img, chord, confidence, direction, cfg.enabled, strum_hand is not None)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _overlay(self, img, chord, confidence, direction, enabled, has_strum):
        h, w = img.shape[:2]
        cv2.rectangle(img, (10, 10), (230, 112), (35, 35, 35), -1)
        text = chord if chord else "UNKNOWN"
        color = (0, 255, 0) if chord else (0, 0, 255)
        cv2.putText(img, f"CHORD: {text}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, .75, color, 2, cv2.LINE_AA)
        cv2.putText(img, f"CONF: {confidence * 100:.0f}%", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (0, 255, 255), 1, cv2.LINE_AA)
        manual = self.state.mode == "수동"
        cv2.putText(img, "INPUT: MANUAL (no model)" if manual else "INPUT: SVM MODEL", (20, 98),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 165, 255) if manual else (0, 255, 0), 1, cv2.LINE_AA)
        last = self.state.last_strum
        if last is not None and time.time() - last["time"] < 0.35:
            arrow = "DOWN" if last["direction"] == "down" else "UP"
            cv2.putText(img, f"STRUM {arrow} {last['chord']}", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 200, 255), 3, cv2.LINE_AA)
        if not enabled:
            cv2.putText(img, "PAUSED", (w - 130, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2, cv2.LINE_AA)

    def on_ended(self):
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
