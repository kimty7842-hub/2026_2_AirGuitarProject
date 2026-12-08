# python -m streamlit run str.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import time

# ==========================================
# 0. 기본 설정
# ==========================================

st.set_page_config(
    page_title="Streamlit 통합 실습",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧪 Streamlit 통합 실습실")
st.write("Streamlit의 다양한 기능을 직접 조작하고 테스트하는 공간입니다.")

st.divider()

# ==========================================
# 1. 텍스트 출력 기능
# ==========================================

st.header("1. 텍스트 출력")

st.title("Title")
st.header("Header")
st.subheader("Subheader")

st.text("일반 텍스트 출력")
st.markdown("**Markdown 굵게** / *기울임* / `코드`")
st.caption("작은 설명 텍스트")
st.code("print('Hello Streamlit')", language="python")

st.success("성공 메시지")
st.info("정보 메시지")
st.warning("경고 메시지")
st.error("오류 메시지")

with st.expander("자세히 보기"):
    st.write("Expander 내부에 숨겨진 내용을 표시합니다.")

# ==========================================
# 2. 입력 위젯
# ==========================================

st.header("2. 입력 위젯")

name = st.text_input("이름 입력", "홍길동")
message = st.text_area("자기소개", "안녕하세요!")

age = st.number_input(
    "나이",
    min_value=1,
    max_value=100,
    value=20
)

score = st.slider(
    "점수 조절",
    min_value=0,
    max_value=100,
    value=50
)

level = st.selectbox(
    "학습 수준",
    ["초급", "중급", "고급"]
)

subjects = st.multiselect(
    "관심 분야",
    ["Python", "AI", "DB", "Unity", "IoT"]
)

gender = st.radio(
    "선택",
    ["남성", "여성", "선택 안 함"],
    horizontal=True
)

agree = st.checkbox("개인정보 수집에 동의합니다.")

enabled = st.toggle("기능 활성화")

color = st.color_picker("색상 선택", "#00AACC")

date = st.date_input("날짜 선택")
selected_time = st.time_input("시간 선택")

if st.button("입력값 확인"):
    st.write({
        "이름": name,
        "자기소개": message,
        "나이": age,
        "점수": score,
        "학습 수준": level,
        "관심 분야": subjects,
        "선택": gender,
        "동의": agree,
        "활성화": enabled,
        "색상": color,
        "날짜": str(date),
        "시간": str(selected_time)
    })

# ==========================================
# 3. 버튼 및 상태 관리
# ==========================================

st.header("3. 버튼과 상태 관리")

if "count" not in st.session_state:
    st.session_state.count = 0

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("증가"):
        st.session_state.count += 1

with col2:
    if st.button("감소"):
        st.session_state.count -= 1

with col3:
    if st.button("초기화"):
        st.session_state.count = 0

st.metric("현재 카운트", st.session_state.count)

# ==========================================
# 4. 레이아웃
# ==========================================

st.header("4. 레이아웃")

col1, col2 = st.columns(2)

with col1:
    st.subheader("왼쪽 영역")
    st.write("Columns 기능")

with col2:
    st.subheader("오른쪽 영역")
    st.write("두 영역을 나누어 표시")

tab1, tab2, tab3 = st.tabs(["탭 1", "탭 2", "탭 3"])

with tab1:
    st.write("첫 번째 탭")

with tab2:
    st.write("두 번째 탭")

with tab3:
    st.write("세 번째 탭")

with st.container(border=True):
    st.write("Container 영역")
    st.button("컨테이너 내부 버튼")

with st.popover("Popover 열기"):
    st.write("팝오버 내부 콘텐츠")
    st.checkbox("팝오버 체크")

with st.sidebar:
    st.header("사이드바")
    sidebar_value = st.slider("사이드바 슬라이더", 0, 100, 30)
    sidebar_option = st.selectbox(
        "사이드바 선택",
        ["A", "B", "C"]
    )
    st.write("슬라이더 값:", sidebar_value)

# ==========================================
# 5. Form
# ==========================================

st.header("5. Form")

with st.form("sample_form"):
    st.subheader("회원 정보 입력")

    form_name = st.text_input("회원 이름")
    form_email = st.text_input("이메일")
    form_age = st.number_input("회원 나이", 1, 100, 20)

    submitted = st.form_submit_button("제출")

    if submitted:
        st.success("폼 제출 완료!")
        st.write(form_name, form_email, form_age)

# ==========================================
# 6. 데이터프레임
# ==========================================

st.header("6. 데이터프레임")

df = pd.DataFrame({
    "이름": ["철수", "영희", "민수", "지수", "수현"],
    "나이": [20, 21, 22, 23, 24],
    "점수": [85, 90, 75, 95, 88],
    "학과": ["컴퓨터", "AI", "컴퓨터", "DB", "AI"]
})

st.subheader("DataFrame")
st.dataframe(df, use_container_width=True)

st.subheader("Static Table")
st.table(df)

st.subheader("Data Editor - 직접 수정 가능")
edited_df = st.data_editor(
    df,
    num_rows="dynamic",
    use_container_width=True
)

st.write("수정된 데이터")
st.write(edited_df)

st.subheader("JSON 출력")
st.json(df.to_dict())

# ==========================================
# 7. 데이터 시각화
# ==========================================

st.header("7. 데이터 시각화")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("막대 그래프")
    st.bar_chart(df, x="이름", y="점수")

with chart_col2:
    st.subheader("선 그래프")
    st.line_chart(df, x="이름", y="점수")

st.subheader("Plotly 그래프")

fig = px.scatter(
    df,
    x="나이",
    y="점수",
    color="학과",
    size="점수",
    hover_name="이름",
    title="나이와 점수의 관계"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Matplotlib 그래프")

fig, ax = plt.subplots()
ax.plot(df["이름"], df["점수"], marker="o")
ax.set_title("학생 점수")
ax.set_xlabel("이름")
ax.set_ylabel("점수")
st.pyplot(fig)

# ==========================================
# 8. 파일 업로드 및 다운로드
# ==========================================

st.header("8. 파일 업로드 및 다운로드")

uploaded_file = st.file_uploader(
    "CSV 파일 업로드",
    type=["csv"]
)

if uploaded_file is not None:
    uploaded_df = pd.read_csv(uploaded_file)

    st.write("업로드된 데이터")
    st.dataframe(uploaded_df)

    st.download_button(
        "CSV 다운로드",
        uploaded_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="download.csv",
        mime="text/csv"
    )

st.download_button(
    "샘플 데이터 다운로드",
    df.to_csv(index=False).encode("utf-8-sig"),
    file_name="sample.csv",
    mime="text/csv"
)

# ==========================================
# 9. 진행률 및 상태 표시
# ==========================================

st.header("9. 진행률 및 상태 표시")

if st.button("작업 시작"):
    progress = st.progress(0)
    status = st.empty()

    for i in range(101):
        progress.progress(i)
        status.text(f"진행 중: {i}%")
        time.sleep(0.01)

    status.success("작업 완료!")

st.subheader("Spinner")

if st.button("로딩 테스트"):
    with st.spinner("데이터 처리 중..."):
        time.sleep(2)
    st.success("처리 완료!")

# ==========================================
# 10. 캐싱
# ==========================================

st.header("10. 캐싱")

@st.cache_data
def generate_data(size):
    time.sleep(2)
    return pd.DataFrame({
        "번호": range(size),
        "값": np.random.randint(1, 100, size)
    })

cache_size = st.number_input(
    "생성 데이터 개수",
    min_value=10,
    max_value=10000,
    value=100,
    step=10
)

if st.button("캐싱 데이터 생성"):
    result = generate_data(cache_size)
    st.write(result)
    st.info("동일한 인수로 다시 호출하면 캐싱된 결과를 사용합니다.")

if st.button("캐시 초기화"):
    generate_data.clear()
    st.success("캐시 초기화 완료")

# ==========================================
# 11. 실시간 데이터 및 메트릭
# ==========================================

st.header("11. 메트릭")

c1, c2, c3 = st.columns(3)

c1.metric("총 사용자", "1,250", "+120")
c2.metric("매출", "₩500,000", "+15%")
c3.metric("오류 수", "3", "-2")

# ==========================================
# 12. 차트 및 지도
# ==========================================

st.header("12. 지도")

map_data = pd.DataFrame({
    "lat": [37.5665, 37.5700, 37.5500],
    "lon": [126.9780, 126.9820, 126.9900]
})

st.map(map_data)

# ==========================================
# 13. 코드 실행 완료
# ==========================================

st.divider()

st.balloons()

st.success("모든 Streamlit 실습 항목을 확인했습니다!")

st.caption("Streamlit Integrated Practice")
