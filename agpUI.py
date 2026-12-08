import streamlit as st

st.set_page_config(
    page_title="AirGuitar",
    page_icon="🎸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #101114;
    --panel: #1d2026;
    --panel-2: #202329;
    --line: #343840;
    --muted: #9ba3b4;
    --green: #00c875;
    --mint: #54e2bb;
}
html, body, [class*="css"] { font-family: 'Inter', 'Noto Sans KR', sans-serif; }
.stApp { background: var(--bg); color: #f4f5f7; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 1.2rem 1.35rem 1rem; max-width: 1500px; }
section[data-testid="stSidebar"] {
    background: #191c21;
    border-right: 1px solid #252930;
}
section[data-testid="stSidebar"] > div { padding-top: 1.1rem; }
.brand { font-size: 1.18rem; font-weight: 800; color: #f7f8fa; letter-spacing: -.4px; }
.side-label {
    color: #a5b4cf; font-size: .72rem; font-weight: 600;
    letter-spacing: .3px; margin: 1.25rem 0 .45rem;
}
.sidebar-foot {
    position: fixed; bottom: 18px; left: 17px; color: #f2f3f5;
    font-size: .78rem; font-weight: 600;
}
.topline { display:flex; justify-content:flex-end; align-items:center; gap:12px; margin:0 0 .65rem; }
.guest {
    color:#00d47c; background:#123326; border-radius:18px;
    padding:4px 11px; font-size:.72rem; font-weight:600;
}
.page-title { font-size:1.35rem; font-weight:800; margin:0; color:#f8f8fa; }
.page-subtitle { font-size:.82rem; color:#aeb5c3; margin:.25rem 0 .95rem; }
.camera-panel {
    height: 236px; border-radius: 9px; background:#202329;
    display:flex; flex-direction:column; align-items:center; justify-content:center;
    border:1px solid #252a32; color:#cbd1dc;
}
.camera-icon { font-size:1.65rem; color:#aab2c2; margin-bottom: .4rem; }
.camera-title { font-size:.85rem; font-weight:600; color:#e2e5eb; }
.camera-status {
    font-size:.7rem; color:#00d47c; background:#123b2b;
    border-radius:15px; padding:3px 10px; margin-top:8px;
}
.metric-card {
    background:#202329; border:1px solid #252a32; border-radius:9px;
    padding:10px 12px; min-height:63px;
}
.metric-label { color:#aeb6c6; font-size:.78rem; margin-bottom:5px; }
.metric-value { color:#fff; font-size:1.15rem; font-weight:800; }
.metric-ready { color:#54e2bb; }
.player-bar {
    display:flex; justify-content:space-between; align-items:center;
    background:#202329; border:1px solid #292e36; border-radius:9px;
    padding:10px 12px; margin-top:14px; color:#dce1e9; font-size:.78rem;
}
div[data-testid="stButton"] button {
    border-radius:8px; border:1px solid #343a44; background:#202329;
    color:#eef1f5; min-height:2.55rem; font-weight:600;
}
div[data-testid="stButton"] button:hover {
    border-color:#00bd70; color:#62e8b5;
}
div[data-testid="stButton"] button[kind="primary"] {
    background:#123b2b; border:1px solid #176a49; color:#67edb7;
}
div[data-testid="stRadio"] label { color:#d8dce5; }
div[data-testid="stRadio"] > label { display:none; }
div[data-testid="stRadio"] div[role="radiogroup"] { gap: .2rem; flex-direction:column; }
div[data-testid="stRadio"] div[role="radiogroup"] label {
    padding: .45rem .55rem; border-radius:6px; width:100%;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover { background:#252a31; }
hr { border-color:#343840; margin:.8rem 0; }
.small-muted { color:#8f98a8; font-size:.73rem; }
[data-testid="stWebRtcStreamer"] { border-radius:9px; overflow:hidden; }
</style>
""", unsafe_allow_html=True)

# ---------- Session state ----------
if "page" not in st.session_state:
    st.session_state.page = "홈"
if "practice" not in st.session_state:
    st.session_state.practice = False
if "current_chord" not in st.session_state:
    st.session_state.current_chord = "G"
if "player_playing" not in st.session_state:
    st.session_state.player_playing = False

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown('<div class="brand">AirGuitar</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">WORKSPACE</div>', unsafe_allow_html=True)
    pages = ["⌂  홈", "🎸  연주하기", "☷  작곡하기", "▥  내 기록"]
    selected = st.radio(
        "workspace",
        pages,
        index=pages.index(next((p for p in pages if p.endswith(st.session_state.page)), pages[0]))
        if any(p.endswith(st.session_state.page) for p in pages) else 0,
        label_visibility="collapsed",
    )
    page_map = {"⌂  홈": "홈", "🎸  연주하기": "연주하기", "☷  작곡하기": "작곡하기", "▥  내 기록": "내 기록"}
    st.session_state.page = page_map[selected]
    st.markdown("---")
    st.markdown('<div class="side-label">SYSTEM</div>', unsafe_allow_html=True)
    if st.button("⚙  설정", use_container_width=True):
        st.session_state.page = "설정"
    st.markdown('<div class="sidebar-foot">♫ &nbsp; AirGuitar Player</div>', unsafe_allow_html=True)

# ---------- Top bar ----------
st.markdown('<div class="topline"><span class="guest">Guest Mode</span><span style="color:#aeb5c3">⚙</span></div>', unsafe_allow_html=True)

if st.session_state.page in ("홈", "연주하기"):
    st.markdown('<div class="page-title">연주 스튜디오</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">손동작으로 기타를 연주해 보세요.</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="small")
    with left:
        st.markdown('<div class="small-muted" style="margin:0 0 6px 2px;">CAMERA INPUT</div>', unsafe_allow_html=True)
        try:
            from streamlit_webrtc import webrtc_streamer, WebRtcMode
            rtc = webrtc_streamer(
                key="airguitar-camera",
                mode=WebRtcMode.SENDONLY,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            camera_on = bool(rtc.state.playing)
            if not camera_on:
                st.caption("카메라 시작 버튼을 눌러 웹캠을 연결하세요.")
        except ImportError:
            camera_on = False
            st.info("실시간 카메라를 사용하려면 `streamlit-webrtc`를 설치하세요.")
            st.camera_input("카메라 미리보기", key="camera_snapshot")

    with right:
        st.markdown('<div class="small-muted" style="margin:0 0 6px 2px;">PLAYING GUIDE</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="camera-panel" style="height:236px;">
          <div style="font-size:1.8rem;color:#8f99aa;margin-bottom:8px;">🎸</div>
          <div class="camera-title">손 모양을 카메라에 보여주세요</div>
          <div class="small-muted" style="margin-top:7px;">손가락 모양 인식 기능 연결 대기 중</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">현재 코드</div>
          <div class="metric-value">{st.session_state.current_chord}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        status = "CAMERA ON" if camera_on else ("PLAYING" if st.session_state.practice else "READY")
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">인식 상태</div>
          <div class="metric-value metric-ready">{status}</div>
        </div>""", unsafe_allow_html=True)

    st.write("")
    b1, b2 = st.columns([3, 1], gap="small")
    with b1:
        if st.button("◉  연주 시작" if not st.session_state.practice else "■  연주 종료",
                     type="primary", use_container_width=True):
            st.session_state.practice = not st.session_state.practice
            st.rerun()
    with b2:
        if st.button("코드 변경", use_container_width=True):
            chords = ["G", "C", "D", "Em", "Am"]
            idx = (chords.index(st.session_state.current_chord) + 1) % len(chords)
            st.session_state.current_chord = chords[idx]
            st.rerun()

    st.markdown("""
    <div class="player-bar">
      <span>♫ &nbsp; AirGuitar Player</span>
      <span style="color:#9ba3b4;">|◀ &nbsp; ◉ &nbsp; ▶| &nbsp; 🔊</span>
    </div>
    """, unsafe_allow_html=True)
    st.caption("※ 현재 버전은 화면과 카메라 연결 UI입니다. 실제 손 모양·코드 인식은 별도의 컴퓨터 비전 모델을 연결해야 합니다.")

elif st.session_state.page == "작곡하기":
    st.markdown('<div class="page-title">작곡 스튜디오</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">코드를 조합해 나만의 진행을 만들어 보세요.</div>', unsafe_allow_html=True)
    name = st.text_input("곡 제목", placeholder="새로운 연습곡")
    progression = st.multiselect("코드 진행", ["G", "C", "D", "Em", "Am", "F"], default=["G", "D", "Em", "C"])
    st.write("  →  ".join(progression) if progression else "코드를 선택하세요.")
    if st.button("진행 저장", type="primary"):
        st.success(f"'{name or '새로운 연습곡'}' 진행을 저장했습니다. (데모)")

elif st.session_state.page == "내 기록":
    st.markdown('<div class="page-title">내 연주 기록</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">연습 기록을 확인할 수 있습니다.</div>', unsafe_allow_html=True)
    st.info("아직 저장된 연주 기록이 없습니다.")

else:
    st.markdown('<div class="page-title">설정</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">AirGuitar 환경을 설정합니다.</div>', unsafe_allow_html=True)
    st.toggle("카메라 자동 연결", value=True)
    st.selectbox("기본 기타 코드", ["G", "C", "D", "Em", "Am"])
    st.selectbox("화면 테마", ["Dark", "Light"], index=0)
