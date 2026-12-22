import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="AI 스마트 전력 소비량 예측 대시보드",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    return joblib.load("power_model_bundle.joblib")


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("모델 파일(power_model_bundle.joblib)이 없습니다. 먼저 `python train.py`를 실행해 주세요.")
    st.stop()

model = bundle["model"]
features = bundle["features"]
lr_rmse = bundle["lr_rmse"]
rf_rmse = bundle["rf_rmse"]
graph_df = bundle["graph_df"]
scatter_df = bundle["scatter_df"]
importance_df = bundle["importance_df"]

# =====================
# 사이드바: 실시간 예측 입력
# =====================
st.sidebar.header("⚙️ 예측 조건 입력")

temp = st.sidebar.slider("기온 (°C)", min_value=-15.0, max_value=40.0, value=25.0, step=0.5)
rain = st.sidebar.number_input("강수량 (mm)", min_value=0.0, max_value=200.0, value=0.0, step=1.0)
wind = st.sidebar.number_input("풍속 (m/s)", min_value=0.0, max_value=30.0, value=2.5, step=0.5)
humidity = st.sidebar.slider("습도 (%)", min_value=0, max_value=100, value=60)

st.sidebar.divider()
month = st.sidebar.selectbox("월", options=list(range(1, 13)), index=6)
hour = st.sidebar.slider("시간 (0~23시)", min_value=0, max_value=23, value=14)

day_map = {"월요일": 0, "화요일": 1, "수요일": 2, "목요일": 3, "금요일": 4, "토요일": 5, "일요일": 6}
day_name = st.sidebar.selectbox("요일", options=list(day_map.keys()), index=2)
day_of_week = day_map[day_name]
is_weekend = 1 if day_of_week >= 5 else 0

# DataFrame 형태로 전달해 Feature Name Warning 방지
input_df = pd.DataFrame(
    [[temp, rain, wind, humidity, month, hour, day_of_week, is_weekend]],
    columns=features,
)
predicted_kwh = float(model.predict(input_df)[0])

# =====================
# 메인 화면: 핵심 지표 (KPI)
# =====================
st.title("⚡ AI 기반 스마트 전력 소비량 예측 시스템")
st.caption("시계열 피처 엔지니어링과 Random Forest 회귀 모델을 적용한 건물 전력 수요 예측 대시보드")

improve_rate = ((lr_rmse - rf_rmse) / lr_rmse) * 100 if lr_rmse > 0 else 0.0

col1, col2, col3 = st.columns(3)
col1.metric(
    label="예상 전력소비량",
    value=f"{predicted_kwh:,.2f} kWh",
    help="사이드바에 입력한 기상 및 시간 조건 기준 예측치입니다.",
)
col2.metric(
    label="Random Forest RMSE",
    value=f"{rf_rmse:,.2f}",
    delta=f"-{lr_rmse - rf_rmse:,.2f} (기준 모델 대비)",
    delta_color="inverse",
)
col3.metric(
    label="Linear Baseline 대비 오차 감소율",
    value=f"{improve_rate:.1f}%",
)

st.divider()

# =====================
# 인터랙티브 시각화 탭
# =====================
tab1, tab2, tab3 = st.tabs(["📈 실제 vs 예측 시계열 추이", "🌡️ 기온-전력 상관관계", "🔍 변수 중요도 분석"])

with tab1:
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=graph_df["datetime"],
            y=graph_df["real"],
            mode="lines+markers",
            name="실제값",
            marker=dict(size=4),
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=graph_df["datetime"],
            y=graph_df["pred"],
            mode="lines+markers",
            name="예측값",
            marker=dict(size=4),
        )
    )
    fig_line.update_layout(
        title=f"테스트 구간 실제 전력량 vs 예측 전력량 (시계열 분할, RMSE={rf_rmse:.2f})",
        xaxis_title="일시",
        yaxis_title="전력 소비량 (kWh)",
        hovermode="x unified",
        xaxis_rangeslider_visible=True,
    )
    st.plotly_chart(fig_line, use_container_width=True)

with tab2:
    fig_scatter = px.scatter(
        scatter_df,
        x="기온(C)",
        y="전력소비량(kWh)",
        color="시간",
        opacity=0.6,
        title="기온과 전력소비량의 관계 (색상: 시간대)",
        color_continuous_scale="Viridis",
    )
    # 사용자가 입력한 조건의 예측 위치를 별표로 표시
    fig_scatter.add_trace(
        go.Scatter(
            x=[temp],
            y=[predicted_kwh],
            mode="markers",
            name="현재 입력 예측치",
            marker=dict(color="red", size=14, symbol="star"),
        )
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    fig_imp = px.bar(
        importance_df,
        x="importance",
        y="feature",
        orientation="h",
        title="모델 예측에 기여한 변수 중요도 (Feature Importance)",
        labels={"importance": "중요도", "feature": "변수"},
    )
    st.plotly_chart(fig_imp, use_container_width=True)