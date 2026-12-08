"""에어기타 사운드 엔진.

두 가지 방식으로 코드 스트로크 소리를 만들어 둡니다(미리 렌더링 -> 재생 지연 최소화).

1) SoundFont(FluidSynth) : repo의 GeneralUser GS .sf2 로 실제 기타 음색 렌더링
   (libfluidsynth 가 있을 때. Windows 는 tools/fluidsynth/bin 의 DLL 사용)
2) Karplus-Strong 합성  : 위가 불가능하면 numpy/scipy 만으로 기타 줄 소리 합성

재생은 AudioPlayer(pygame.mixer) 로 PC 스피커에서 하거나,
WAV 바이트를 만들어 브라우저(st.audio)에서 재생할 수 있습니다.
"""
from __future__ import annotations

import io
import os
import threading
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SOUNDFONT_PATH = BASE_DIR / "soundfont" / "GeneralUser GS v1.472.sf2"
FLUIDSYNTH_BIN = BASE_DIR / "tools" / "fluidsynth" / "bin"

SAMPLE_RATE = 44100
DURATION = 3.2          # 한 번 스트로크 소리 길이(초)
STRUM_GAP = 0.030       # 줄과 줄 사이 시간 간격(초)

# 코드별 보이싱 (MIDI 노트, 낮은 줄 -> 높은 줄) — 1_collect_data 의 라벨과 동일
CHORDS = {
    "C":   [48, 52, 55, 60, 64],
    "D":   [50, 57, 62, 66],
    "Em":  [40, 47, 52, 55, 59, 64],
    "F":   [41, 48, 53, 57, 60, 65],
    "G":   [43, 47, 50, 55, 59, 67],
    "Am7": [45, 52, 55, 60, 64],
    "Bm":  [47, 54, 59, 62, 66],
    # 보너스: 학습 라벨에 없지만 연습용으로 쓸 수 있는 코드
    "Am":  [45, 52, 57, 60, 64],
}

# 음색 이름 -> (FluidSynth 프로그램 번호, Karplus-Strong 밝기)
TONES = {
    "어쿠스틱 (스틸)":   (25, 0.55),
    "클래식 (나일론)":   (24, 0.25),
    "클린 일렉":         (27, 0.70),
    "오버드라이브":      (29, 0.85),
    "디스토션":          (30, 0.95),
}
DEFAULT_TONE = "어쿠스틱 (스틸)"


# ----------------------------------------------------------------------------
# Karplus-Strong (scipy lfilter 로 벡터화)
# ----------------------------------------------------------------------------
def _karplus_strong(freq: float, duration: float, brightness: float, seed: int) -> np.ndarray:
    """루프 지연 = 정수 N + 평균필터 0.5샘플 + all-pass 소수 지연 -> 정확한 음정."""
    from scipy.signal import lfilter

    sr = SAMPLE_RATE
    total = sr / freq                         # 한 주기(샘플, 소수)
    n_int = int(np.floor(total - 0.5))
    frac = total - 0.5 - n_int                # 0 <= frac < 1
    c = (1.0 - frac) / (1.0 + frac)           # 1차 all-pass 계수 (DC 지연 = frac)

    # 줄 감쇠(60dB 감쇠 시간): 저음일수록 길게
    t60 = float(np.clip(4.2 - 0.0035 * freq, 1.2, 4.0))
    g = 10.0 ** (-3.0 / (freq * t60))

    # Y = X(1 + c z^-1) / [(1 + c z^-1) - g z^-N * 0.5(1 + z^-1) * (c + z^-1)]
    loop = g * np.convolve([0.5, 0.5], [c, 1.0])          # 길이 3
    den = np.zeros(n_int + len(loop))
    den[0] = 1.0
    den[1] += c
    den[n_int:n_int + len(loop)] -= loop
    num = np.array([1.0, c])

    # 여기 신호: 노이즈 버스트 (밝기가 낮을수록 부드러운 피킹)
    rng = np.random.default_rng(seed)
    n_exc = int(total) + 2
    exc = rng.uniform(-1.0, 1.0, n_exc)
    k = max(1, int(round((1.0 - brightness) * 6)))
    if k > 1:
        exc = np.convolve(exc, np.ones(k) / k, mode="same")
    beta = max(1, int(n_exc * 0.18))                      # 줄의 약 1/5 지점을 튕기는 콤 효과
    comb = exc.copy()
    comb[beta:] -= 0.8 * exc[:-beta]
    exc = comb - comb.mean()

    x = np.zeros(int(sr * duration))
    x[:n_exc] = exc
    return lfilter(num, den, x).astype(np.float32)


def _body_resonance(sig: np.ndarray) -> np.ndarray:
    """어쿠스틱 기타 몸통 공명을 흉내내는 가벼운 필터."""
    from scipy.signal import iirpeak, lfilter

    out = sig.copy()
    for f0, q, gain in ((98.0, 4.0, 0.55), (205.0, 5.0, 0.35), (420.0, 6.0, 0.18)):
        b, a = iirpeak(f0 / (SAMPLE_RATE / 2), q)
        out += gain * lfilter(b, a, sig)
    return out


class _KarplusBackend:
    name = "Karplus-Strong 합성"

    def __init__(self):
        self._cache = {}

    def render_note(self, tone: str, midi: int) -> np.ndarray:
        key = (tone, midi)
        if key not in self._cache:
            brightness = TONES[tone][1]
            freq = 440.0 * 2.0 ** ((midi - 69) / 12.0)
            self._cache[key] = _karplus_strong(freq, DURATION, brightness, seed=midi)
        return self._cache[key]

    def render_strum(self, tone: str, notes, direction: str) -> np.ndarray:
        order = list(notes) if direction == "down" else list(reversed(notes))
        vel = 1.0 if direction == "down" else 0.82
        out = np.zeros(int(SAMPLE_RATE * DURATION), dtype=np.float32)
        for i, midi in enumerate(order):
            note = self.render_note(tone, midi)
            off = int(i * STRUM_GAP * SAMPLE_RATE)
            w = vel * float(np.clip(1.1 - (midi - 40) * 0.012, 0.6, 1.1))   # 저음 줄을 약간 크게
            out[off:] += w * note[: len(out) - off]
        out = _body_resonance(out)
        return out.astype(np.float32)


# ----------------------------------------------------------------------------
# SoundFont (FluidSynth)
# ----------------------------------------------------------------------------
def _import_fluidsynth():
    """fluidsynth 모듈 import (Windows 는 repo 의 DLL 폴더를 먼저 등록)."""
    if os.name == "nt" and FLUIDSYNTH_BIN.is_dir():
        os.environ["PATH"] = str(FLUIDSYNTH_BIN) + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(FLUIDSYNTH_BIN))
        except (AttributeError, OSError):
            pass
    import fluidsynth  # noqa: WPS433
    return fluidsynth


class _SoundFontBackend:
    name = "SoundFont (GeneralUser GS)"

    def __init__(self):
        if not SOUNDFONT_PATH.is_file():
            raise FileNotFoundError(f"SoundFont 없음: {SOUNDFONT_PATH}")
        fluidsynth = _import_fluidsynth()
        self._lock = threading.Lock()
        self.synth = fluidsynth.Synth(gain=0.9, samplerate=float(SAMPLE_RATE))
        self.sfid = self.synth.sfload(str(SOUNDFONT_PATH))
        if self.sfid == -1:
            raise RuntimeError("SoundFont 로딩 실패")
        self._program = None
        # 동작 점검: 소리가 실제로 나오는지 확인
        test = self.render_strum(DEFAULT_TONE, [52, 59], "down")
        if float(np.max(np.abs(test))) < 1e-3:
            raise RuntimeError("SoundFont 렌더링 결과가 무음입니다.")

    def _select(self, tone: str):
        program = TONES[tone][0]
        if self._program != program:
            self.synth.program_select(0, self.sfid, 0, program)
            self._program = program

    def render_strum(self, tone: str, notes, direction: str) -> np.ndarray:
        order = list(notes) if direction == "down" else list(reversed(notes))
        vel = 100 if direction == "down" else 82
        total = int(SAMPLE_RATE * DURATION)
        gap = int(STRUM_GAP * SAMPLE_RATE)
        with self._lock:
            self._select(tone)
            chunks, produced = [], 0
            for i, midi in enumerate(order):
                target = i * gap
                if target > produced:
                    chunks.append(self._samples(target - produced))
                    produced = target
                self.synth.noteon(0, int(midi), vel - i * 2)
            if total > produced:
                chunks.append(self._samples(total - produced))
            for midi in order:
                self.synth.noteoff(0, int(midi))
            # 다음 렌더링에 소리가 새지 않도록 꼬리를 비운다
            self.synth.all_sounds_off(0)
            self._samples(SAMPLE_RATE // 4)
        data = np.concatenate(chunks) if chunks else np.zeros(total, dtype=np.float32)
        return data[:total].astype(np.float32)

    def _samples(self, n: int) -> np.ndarray:
        raw = np.asarray(self.synth.get_samples(int(n)), dtype=np.float32) / 32768.0
        return raw.reshape(-1, 2).mean(axis=1)   # 스테레오 -> 모노


# ----------------------------------------------------------------------------
# 공개 API
# ----------------------------------------------------------------------------
def _fade_tail(sig: np.ndarray, seconds: float = 0.35) -> np.ndarray:
    n = int(SAMPLE_RATE * seconds)
    sig = sig.copy()
    sig[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return sig


class GuitarSynth:
    """코드 스트로크를 렌더링하고 캐시한다. backend: 'auto' | 'soundfont' | 'karplus'."""

    def __init__(self, backend: str = "auto"):
        self.backend = None
        self.backend_error = None
        if backend in ("auto", "soundfont"):
            try:
                self.backend = _SoundFontBackend()
            except Exception as exc:  # DLL 없음, sf2 없음 등
                self.backend_error = f"{type(exc).__name__}: {exc}"
                if backend == "soundfont":
                    raise
        if self.backend is None:
            self.backend = _KarplusBackend()
        self._cache: dict[tuple, np.ndarray] = {}
        self._wav_cache: dict[tuple, bytes] = {}
        self._lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        return self.backend.name

    @property
    def supports_tones(self) -> bool:
        return True

    def strum(self, chord: str, direction: str = "down", tone: str = DEFAULT_TONE) -> np.ndarray:
        """float32 모노 파형(-1~1)을 반환."""
        if chord not in CHORDS:
            raise KeyError(f"알 수 없는 코드: {chord}")
        if tone not in TONES:
            tone = DEFAULT_TONE
        key = (tone, chord, direction)
        with self._lock:
            if key not in self._cache:
                sig = self.backend.render_strum(tone, CHORDS[chord], direction)
                peak = float(np.max(np.abs(sig))) + 1e-9
                sig = _fade_tail(sig / peak * 0.9)
                self._cache[key] = sig.astype(np.float32)
            return self._cache[key]

    def prerender(self, chords=None, tone: str = DEFAULT_TONE):
        for chord in chords or CHORDS:
            for direction in ("down", "up"):
                self.strum(chord, direction, tone)

    def wav_bytes(self, chord: str, direction: str = "down", tone: str = DEFAULT_TONE,
                  volume: float = 1.0) -> bytes:
        key = (tone, chord, direction, round(volume, 2))
        if key not in self._wav_cache:
            sig = self.strum(chord, direction, tone) * float(np.clip(volume, 0.0, 1.0))
            pcm = (np.clip(sig, -1.0, 1.0) * 32767).astype("<i2").tobytes()
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(pcm)
            self._wav_cache[key] = buf.getvalue()
        return self._wav_cache[key]


class AudioPlayer:
    """pygame.mixer 로 PC 스피커에 재생. 장치가 없으면 available=False."""

    def __init__(self, synth: GuitarSynth):
        self.synth = synth
        self.available = False
        self.error = None
        self._channel = None
        self._pg = None
        self._sounds: dict[tuple, object] = {}
        self._lock = threading.Lock()
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.pre_init(SAMPLE_RATE, -16, 1, 512)
            pygame.mixer.init()
            if pygame.mixer.get_init() is None:
                raise RuntimeError("mixer 초기화 실패")
            pygame.mixer.set_num_channels(8)
            self._pg = pygame
            self.available = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _sound(self, chord, direction, tone):
        key = (tone, chord, direction)
        if key not in self._sounds:
            sig = self.synth.strum(chord, direction, tone)
            pcm = np.ascontiguousarray((sig * 32767).astype(np.int16))
            fmt = self._pg.mixer.get_init()
            if fmt and fmt[2] == 2:                      # 믹서가 스테레오로 열린 경우
                pcm = np.ascontiguousarray(np.column_stack((pcm, pcm)))
            self._sounds[key] = self._pg.mixer.Sound(buffer=pcm.tobytes())
        return self._sounds[key]

    def play(self, chord: str, direction: str = "down", tone: str = DEFAULT_TONE,
             volume: float = 0.8) -> bool:
        if not self.available:
            return False
        with self._lock:
            sound = self._sound(chord, direction, tone)
            sound.set_volume(float(np.clip(volume, 0.0, 1.0)))
            if self._channel is not None and self._channel.get_busy():
                self._channel.fadeout(120)               # 이전 코드 여운을 짧게 끊는다
            channel = self._pg.mixer.find_channel(True)
            channel.play(sound)
            self._channel = channel
        return True
