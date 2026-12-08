# 실행: streamlit run app0.py
"""🎸 Air Guitar — 웹캠으로 코드를 인식하고, 손을 휘두르면 기타 소리가 납니다.

- 왼손(코드 손): 1~2단계에서 학습한 SVM 이 코드를 인식
- 오른손(스트로크 손): 위/아래로 휘두르면 스트로크
- 소리: repo 의 SoundFont(GeneralUser GS) 기타 음색 (불가 시 합성음으로 자동 대체)
- 필요한 모델 파일(hand_landmarker.task, SVM 모델)은 화면에서 직접 업로드할 수 있습니다.
"""
import inspect
import os
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from air_guitar_common import DATASET_DIR, HAND_MODEL_PATH, SVM_MODEL_PATH, CHORD_LABELS, TARGET_HAND
from air_guitar_engine import (
    AirGuitarProcessor, EngineSettings, ensure_hand_model, load_svm_model,
)
from guitar_audio import AudioPlayer, CHORDS, DEFAULT_TONE, TONES, GuitarSynth

st.set_page_config(page_title="Air Guitar", page_icon="🎸", layout="wide")

# Streamlit 버전에 따라 버튼 너비 인자가 다르다 (use_container_width -> width="stretch")
FULL = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
        else {"use_container_width": True})

st.markdown("""
<style>
.block-container { padding-top: 2.2rem; max-width: 1400px; }
.chord-big { text-align:center; font-size:4.6rem; font-weight:800; line-height:1.1; margin:.2rem 0 .1rem; }
.chord-big.off { color:#6b7280; }
.chord-sub { text-align:center; color:#9ba3b4; font-size:.85rem; }
.chord-detail { text-align:left; color:#9ba3b4; font-size:.8rem; margin-top:.5rem; }
.chip-row { display:flex; flex-wrap:wrap; gap:6px; margin:.4rem 0 .2rem; }
.chip { padding:3px 11px; border-radius:14px; background:#202329; border:1px solid #343840;
        color:#cbd1dc; font-size:.8rem; font-weight:600; }
.chip.on { background:#123b2b; border-color:#00c875; color:#67edb7; }
.pill { display:inline-block; padding:2px 10px; border-radius:12px; font-size:.74rem; font-weight:600; }
.pill.ok { background:#123b2b; color:#67edb7; } .pill.warn { background:#3b2f12; color:#f0c674; }
.pill.bad { background:#3b1a1a; color:#ff8a8a; }
</style>
""", unsafe_allow_html=True)

# 브라우저 자동 번역(Chrome 등)이 0.25초마다 갱신되는 텍스트 노드를 <font> 로 감싸면
# React 가 "removeChild ... not a child of this node" 오류를 낸다 → 번역을 막는다.
components.html(
    "<script>"
    "try{const d=window.parent.document;"
    "d.documentElement.setAttribute('translate','no');"
    "d.documentElement.classList.add('notranslate');"
    "if(!d.querySelector('meta[name=google][content=notranslate]')){"
    "const m=d.createElement('meta');m.name='google';m.content='notranslate';d.head.appendChild(m);}"
    "}catch(e){}"
    "</script>",
    height=0,
)


# ----------------------------------------------------------------------------
# 공유 자원 (서버 프로세스에서 한 번만 준비)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="기타 소리를 준비하는 중...")
def get_audio():
    synth = GuitarSynth("auto")
    synth.prerender()
    return synth, AudioPlayer(synth)


@st.cache_resource(show_spinner="손 인식 모델을 준비하는 중...")
def prepare_hand_model():
    try:
        ensure_hand_model()
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


synth, player = get_audio()
hand_model_error = prepare_hand_model()
if hand_model_error:
    prepare_hand_model.clear()          # 다음 실행 때 다시 시도

if "settings" not in st.session_state:
    st.session_state.settings = EngineSettings()
if "last_event" not in st.session_state:
    st.session_state.last_event = 0
settings: EngineSettings = st.session_state.settings

svm_loaded, svm_error = load_svm_model()
svm_ready = svm_loaded is not None


# ----------------------------------------------------------------------------
# 📁 모델 파일 업로드
# ----------------------------------------------------------------------------
def _upload_password():
    """Secrets 에 UPLOAD_PASSWORD 가 설정돼 있으면 업로드 시 비밀번호를 요구한다."""
    try:
        return st.secrets.get("UPLOAD_PASSWORD")
    except Exception:
        return None


def _validate_hand_model(data: bytes):
    # .task 파일은 zip 묶음이라 'PK' 로 시작한다
    if len(data) < 1024 or data[:2] != b"PK":
        return "hand_landmarker.task 파일이 아닌 것 같아요 (zip 형식이어야 합니다)."
    return None


def _validate_svm_model(data: bytes):
    if len(data) == 0:
        return "빈 파일이에요."
    return None


def _reload_models():
    """업로드 후 캐시된 로드 결과를 비워 새 파일을 다시 읽게 한다."""
    prepare_hand_model.clear()
    for name in ("clear", "cache_clear"):
        fn = getattr(load_svm_model, name, None)
        if callable(fn):
            fn()


def _save_upload(data: bytes, target: Path, validator):
    """반환: 'saved' | 'same' | 오류 메시지(str)"""
    err = validator(data)
    if err:
        return err
    target = Path(target)
    try:
        if target.exists() and target.read_bytes() == data:
            return "same"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)         # 쓰는 도중 읽히는 일이 없도록 한 번에 교체
        return "saved"
    except Exception as exc:
        return f"저장 실패: {type(exc).__name__}: {exc}"


def upload_section(expanded: bool):
    with st.expander("📁 필요 파일 업로드 (모델 파일)", expanded=expanded):
        msg = st.session_state.pop("upload_msg", None)
        if msg:
            st.success(msg)

        pw = _upload_password()
        if pw:
            typed = st.text_input("업로드 비밀번호", type="password")
            if typed != pw:
                st.info("비밀번호를 입력하면 업로드할 수 있어요.")
                return
        else:
            st.warning(
                "SVM 모델(.pkl/.joblib)은 불러올 때 코드가 실행될 수 있는 형식이에요. "
                "공개 배포 앱이라면 Secrets 에 `UPLOAD_PASSWORD` 를 설정해 아무나 올리지 못하게 하세요.")

        c1, c2 = st.columns(2)

        with c1:
            hand_ok = HAND_MODEL_PATH.exists() and not hand_model_error
            st.markdown(f"**손 인식 모델** `{HAND_MODEL_PATH.name}` &nbsp; "
                        + ('<span class="pill ok">있음</span>' if hand_ok else '<span class="pill bad">없음</span>'),
                        unsafe_allow_html=True)
            up_hand = st.file_uploader("hand_landmarker.task 올리기", key="up_hand")

        with c2:
            st.markdown(f"**코드 분류 모델** `{SVM_MODEL_PATH.name}` &nbsp; "
                        + ('<span class="pill ok">있음</span>' if svm_ready else '<span class="pill warn">없음</span>'),
                        unsafe_allow_html=True)
            up_svm = st.file_uploader(f"{SVM_MODEL_PATH.name} 올리기", key="up_svm")

        saved = []
        for up, target, validator, label in (
            (up_hand, HAND_MODEL_PATH, _validate_hand_model, "손 인식 모델"),
            (up_svm, SVM_MODEL_PATH, _validate_svm_model, "코드 분류 모델"),
        ):
            if up is None:
                continue
            result = _save_upload(up.getvalue(), target, validator)
            if result == "saved":
                saved.append(label)
            elif result != "same":
                st.error(f"{label}: {result}")

        if saved:
            _reload_models()
            st.session_state["upload_msg"] = (
                f"{', '.join(saved)} 업로드 완료. 카메라가 켜져 있다면 STOP 후 다시 START 하세요.")
            st.rerun()

        st.caption(
            "※ Streamlit Community Cloud 는 앱이 재부팅/재배포되면 업로드한 파일이 사라져요. "
            "계속 쓰려면 파일을 GitHub 저장소의 dataset/ 폴더에 커밋하세요.")


# ----------------------------------------------------------------------------
# ⚙ 기타 설정
# ----------------------------------------------------------------------------
@st.dialog("⚙ 기타 설정")
def settings_dialog():
    s = settings
    tones = list(TONES)
    s.tone = st.selectbox("기타 음색", tones, index=tones.index(s.tone) if s.tone in tones else 0)
    s.volume = st.slider("볼륨", 0, 100, int(s.volume * 100)) / 100
    s.strum_sensitivity = st.slider(
        "스트로크 속도 기준 (낮을수록 살짝만 휘둘러도 연주)", 1.5, 7.0, float(s.strum_sensitivity), 0.5)
    s.strum_mode = "both" if st.radio(
        "스트로크 방향", ["아래·위 모두", "아래로만"], horizontal=True,
        index=0 if s.strum_mode == "both" else 1) == "아래·위 모두" else "down"
    modes = {"자동 (모델 있으면 손 모양 인식)": "auto", "손 모양 인식 (SVM)": "svm", "수동 선택": "manual"}
    labels = list(modes)
    pick = st.radio("코드 입력 방식", labels, index=list(modes.values()).index(s.input_mode))
    s.input_mode = modes[pick]
    if s.input_mode == "manual" or (s.input_mode == "auto" and not svm_ready):
        names = list(CHORD_LABELS.values())
        s.manual_chord = st.selectbox("수동 코드", names, index=names.index(s.manual_chord) if s.manual_chord in names else 0)
    s.confidence_threshold = st.slider("코드 인식 최소 신뢰도", 0.05, 0.90, float(s.confidence_threshold), 0.05)
    outs = {"자동 (PC 스피커 → 안 되면 브라우저)": "auto", "PC 스피커 (이 프로그램이 실행 중인 컴퓨터)": "pc",
            "브라우저 (약간의 지연)": "browser", "소리 끄기": "off"}
    pick = st.radio("소리 출력", list(outs), index=list(outs.values()).index(s.output))
    s.output = outs[pick]
    s.show_landmarks = st.checkbox("화면에 손 뼈대 표시", value=s.show_landmarks)
    if st.button("닫기", type="primary", **FULL):
        st.rerun()


# ----------------------------------------------------------------------------
# 실시간 패널 (0.25초마다 부분 갱신)
# ----------------------------------------------------------------------------
def chord_chips(active):
    chips = "".join(f'<span class="chip {"on" if c == active else ""}">{c}</span>'
                    for c in CHORD_LABELS.values())
    return f'<div class="chip-row">{chips}</div>'


def render_block(inner_html):
    """패널 전체를 하나의 markdown 요소로 그려 DOM 구조(요소 개수)를 항상 일정하게 유지한다."""
    st.markdown(f'<div translate="no" class="notranslate">{inner_html}</div>', unsafe_allow_html=True)


def live_panel(ctx):
    proc = ctx.video_processor if ctx is not None else None
    if proc is None:
        render_block(
            '<div class="chord-big off">—</div>'
            '<div class="chord-sub">카메라 <b>START</b> 를 눌러 시작하세요</div>'
            + chord_chips(None)
        )
        return

    snap = proc.snapshot()
    cls = "chord-big" if snap.chord else "chord-big off"
    mode_txt = ("🟠 수동 코드 (모델 미사용)" if snap.mode == "수동" else "🟢 SVM 모델로 인식 중") if snap.mode else ""

    details = []
    if snap.mode == "SVM" and snap.chord_hand:
        if not snap.feat_ok:
            details.append("⚠ 손 특징 추출 실패 (손이 너무 작거나 일부만 보임)")
        else:
            top = " · ".join(f"{n} {p * 100:.0f}%" for n, p in snap.top3) or "-"
            warn = " ⚠ 학습 데이터와 크게 다름" if snap.ood > 6 else ""
            details.append(f"예측 Top3: {top}<br>특징 이탈도 {snap.ood:.1f}{warn}")

    hands = (f"코드 손 {'✅' if snap.chord_hand else '❌'} / 스트로크 손 {'✅' if snap.strum_hand else '❌'}")
    last = snap.last_strum
    if last:
        arrow = "⬇ 다운" if last["direction"] == "down" else "⬆ 업"
        details.append(f"마지막 연주: <b>{last['chord']}</b> {arrow} · 총 {snap.strum_count}회 · {hands}")
    else:
        details.append(f"{hands} · 아직 연주 없음")

    render_block(
        f'<div class="{cls}">{snap.chord or "?"}</div>'
        f'<div class="chord-sub">{mode_txt}<br>신뢰도 {snap.confidence * 100:.0f}% · {snap.status}</div>'
        + chord_chips(snap.chord)
        + f'<div class="chord-detail">{"<br>".join(details)}</div>'
    )
    if snap.error:
        st.warning(snap.error)

    # 브라우저 출력 모드: 새 스트로크를 st.audio 로 자동 재생
    ev = proc.pop_event(st.session_state.last_event)
    if ev is not None:
        st.session_state.last_event = ev["id"]
        if time.time() - ev["time"] < 1.5:           # 너무 오래된 이벤트는 건너뜀
            wav = synth.wav_bytes(ev["chord"], ev["direction"], settings.tone, settings.volume)
            wav += ev["id"].to_bytes(4, "little")     # 같은 소리도 새 파일로 인식시켜 다시 재생
            st.audio(wav, format="audio/wav", autoplay=True)


# ----------------------------------------------------------------------------
# 화면
# ----------------------------------------------------------------------------
st.title("🎸 Air Guitar")

# 필요한 파일이 없거나 손 인식 모델 준비에 실패했으면 업로드 영역을 펼쳐서 보여준다
upload_section(expanded=bool(hand_model_error) or not svm_ready)

camera_col, chord_col = st.columns([2.5, 1.2])

with camera_col:
    st.subheader("캠 화면")

    def processor_factory():
        return AirGuitarProcessor(settings, synth, player)

    ctx = webrtc_streamer(
        key="air-guitar",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=processor_factory,
        media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
        video_html_attrs={"style": {"width": "100%", "maxWidth": "720px", "borderRadius": "8px"}, "controls": False,
                          "autoPlay": True, "muted": True},
    )

    btn1, btn2, btn3 = st.columns([1, 1.2, 1.5])
    with btn1:
        playing = settings.enabled
        if st.button("■ 정지" if playing else "▶ 연주", type="secondary" if playing else "primary", **FULL):
            settings.enabled = not settings.enabled
            st.rerun()
    with btn2:
        if st.button("⚙ 기타 설정", **FULL):
            settings_dialog()
    with btn3:
        st.caption("🔊 소리 **켜짐**" if settings.enabled else "🔇 소리 꺼짐 — ▶ 연주를 누르세요")

with chord_col:
    st.subheader("현재 코드")
    with st.container(border=True):
        run_every = 0.25 if (ctx is not None and ctx.state.playing) else None
        st.fragment(run_every=run_every)(live_panel)(ctx)

    st.subheader("소리 테스트")
    with st.container(border=True):
        test_chord = st.selectbox("코드", list(CHORD_LABELS.values()), index=4, label_visibility="collapsed")
        t1, t2 = st.columns(2)
        direction = None
        with t1:
            if st.button("⬇ 다운", **FULL):
                direction = "down"
        with t2:
            if st.button("⬆ 업", **FULL):
                direction = "up"
        if direction:
            st.audio(synth.wav_bytes(test_chord, direction, settings.tone, settings.volume),
                     format="audio/wav", autoplay=True)
        st.caption("카메라 없이도 기타 소리를 확인할 수 있어요.")

# ----------------------------------------------------------------------------
# 상태 / 사용법
# ----------------------------------------------------------------------------
with st.expander("사용 방법 · 시스템 상태"):
    hand_name = {"Left": "왼손", "Right": "오른손", None: "첫 번째 손"}[TARGET_HAND]
    other = {"Left": "오른손", "Right": "왼손", None: "두 번째 손"}[TARGET_HAND]
    st.markdown(
        f"1. 카메라 **START** → 2. **▶ 연주** 누르기 → 3. **{hand_name}** 으로 코드 모양을 잡고 "
        f"→ 4. **{other}** 을 위/아래로 빠르게 휘두르면 스트로크!  \n"
        "손이 너무 느리면 ⚙ 기타 설정에서 *스트로크 속도 기준*을 낮추세요.")

    def pill(text, kind):
        return f'<span class="pill {kind}">{text}</span>'

    rows = [
        ("코드 분류 모델", pill("로드됨", "ok") if svm_ready else pill("없음 → 수동 코드 모드", "warn"),
         f"{len(svm_loaded[1])}개 코드: {', '.join(svm_loaded[1])}" if svm_ready else (svm_error or "")),
        ("손 인식 모델", pill("준비됨", "ok") if not hand_model_error else pill("준비 실패", "bad"),
         str(HAND_MODEL_PATH.name) if not hand_model_error else hand_model_error),
        ("소리 엔진", pill("SoundFont" if "SoundFont" in synth.backend_name else "합성음 대체",
                          "ok" if "SoundFont" in synth.backend_name else "warn"),
         synth.backend_name + (f" — {synth.backend_error}" if synth.backend_error else "")),
        ("PC 스피커 출력", pill("사용 가능", "ok") if player.available else pill("불가 → 브라우저 재생", "warn"),
         player.error or "pygame.mixer"),
    ]
    for name, badge, detail in rows:
        st.markdown(f"**{name}** &nbsp; {badge} &nbsp; <span style='color:#9ba3b4;font-size:.8rem'>{detail}</span>",
                    unsafe_allow_html=True)
    st.markdown("**모델 파일 위치 확인**")
    st.code(f"찾는 경로: {SVM_MODEL_PATH}\n존재 여부: {SVM_MODEL_PATH.exists()}", language="text")
    files = sorted(DATASET_DIR.glob("*")) if DATASET_DIR.exists() else []
    st.caption("dataset 폴더 내용: " + (", ".join(f"{f.name} ({f.stat().st_size // 1024}KB)" for f in files) or "비어 있음"))
    if not svm_ready:
        st.info("`1_collect_data.py` 로 손 모양 데이터를 모으고 `2_train_model.py` 로 학습하면 "
                f"`{SVM_MODEL_PATH.relative_to(DATASET_DIR.parent)}` 가 생겨 손 모양 자동 인식이 켜집니다. "
                "그 전에는 ⚙ 설정의 '수동 코드'로 스트로크 연주를 체험할 수 있습니다.")
