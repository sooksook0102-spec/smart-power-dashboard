import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_geolocation import streamlit_geolocation

st.set_page_config(
    page_title="AI 스마트 전력 소비량 예측 대시보드",
    page_icon="⚡",
    layout="wide",
)

# 위치 권한 미허용 시 사용할 기본 도시 목록 (보조 수단)
FALLBACK_CITIES = {
    "서울": (37.5665, 126.9780),
    "청주": (36.6424, 127.4890),
    "대전": (36.3504, 127.3845),
    "부산": (35.1796, 129.0756),
    "인천": (37.4563, 126.7052),
    "제주": (33.4996, 126.5312),
}


@st.cache_resource
def load_bundle():
    return joblib.load("power_model_bundle.joblib")


@st.cache_data(ttl=3600)
def reverse_geocode(lat: float, lon: float) -> str:
    """위도·경도를 한글 지역명(시/구)으로 변환"""
    try:
        url = "https://api.bigdatacloud.net/data/reverse-geocode-client"
        params = {
            "latitude": lat,
            "longitude": lon,
            "localityLanguage": "ko",
        }
        res = requests.get(url, params=params, timeout=5)
        res.raise_for_status()
        data = res.json()

        parts = []
        for key in ("principalSubdivision", "city", "locality"):
            val = data.get(key)
            if val and val not in parts:
                parts.append(val)

        if parts:
            return " ".join(parts[:3])
    except requests.RequestException:
        pass
    return f"내 위치 ({lat:.2f}, {lon:.2f})"


@st.cache_data(ttl=600)  # 10분마다 최신 날씨 갱신
def fetch_live_weather(lat: float, lon: float):
    """Open-Meteo 무료 API로 현재 날씨 + 향후 24시간 예보 수신"""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "wind_speed_unit": "ms",  # 학습 데이터(m/s)와 단위 통일
        "timezone": "Asia/Seoul",
        "forecast_days": 2,
    }
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    return response.json()


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("모델 파일(power_model_bundle.joblib)이 없습니다. 먼저 `py train.py`를 실행해 주세요.")
    st.stop()

model = bundle["model"]
features = bundle["features"]
lr_rmse = bundle["lr_rmse"]
rf_rmse = bundle["rf_rmse"]
graph_df = bundle["graph_df"]
scatter_df = bundle["scatter_df"]
importance_df = bundle["importance_df"]

# =====================
# 사이드바: 모드 선택 및 위치/조건 입력
# =====================
st.sidebar.header("⚙️ 예측 모드 설정")
mode = st.sidebar.radio(
    "입력 방식 선택",
    ["📍 내 위치 실시간 날씨", "🎛️ 수동 시뮬레이션"],
)

forecast_df = None
live_info_text = ""
location_name = ""

if mode == "📍 내 위치 실시간 날씨":
    st.sidebar.markdown("**1) 아래 아이콘을 눌러 내 위치 허용**")
    location = streamlit_geolocation()

    has_gps = (
        location is not None
        and location.get("latitude") is not None
        and location.get("longitude") is not None
    )

    if has_gps:
        lat = float(location["latitude"])
        lon = float(location["longitude"])
        location_name = reverse_geocode(lat, lon)
        st.sidebar.success(f"내 위치 감지됨: {location_name}")
    else:
        st.sidebar.caption("위치 허용 전이거나 차단된 경우 아래 도시 기준으로 조회됩니다.")
        fallback_city = st.sidebar.selectbox(
            "대체 도시 선택 (위치 미허용 시)",
            list(FALLBACK_CITIES.keys()),
            index=0,
        )
        lat, lon = FALLBACK_CITIES[fallback_city]
        location_name = fallback_city

    if st.sidebar.button("🔄 최신 날씨 새로고침"):
        fetch_live_weather.clear()

    try:
        weather_data = fetch_live_weather(lat, lon)
        cur = weather_data["current"]
        now_dt = pd.to_datetime(cur["time"])

        temp = float(cur["temperature_2m"])
        rain = float(cur["precipitation"])
        wind = float(cur["wind_speed_10m"])
        humidity = float(cur["relative_humidity_2m"])

        month = int(now_dt.month)
        hour = int(now_dt.hour)
        day_of_week = int(now_dt.dayofweek)
        is_weekend = 1 if day_of_week >= 5 else 0

        day_names = ["월", "화", "수", "목", "금", "토", "일"]
        source_badge = "GPS 연동" if has_gps else "기본 도시"
        live_info_text = (
            f"📍 **{location_name}** ({source_badge} · {now_dt.strftime('%Y-%m-%d %H:%M')} {day_names[day_of_week]}요일) | "
            f"기온 **{temp}°C** · 습도 **{humidity:.0f}%** · 풍속 **{wind}m/s** · 강수량 **{rain}mm**"
        )

        st.sidebar.divider()
        st.sidebar.markdown(
            f"""
            **수신된 실시간 기상**
            - **지역:** {location_name}
            - **기온:** {temp} °C
            - **습도:** {humidity:.0f} %
            - **풍속:** {wind} m/s
            - **강수량:** {rain} mm
            """
        )

        # 향후 24시간 예보 데이터프레임 생성 및 일괄 예측
        hourly = weather_data["hourly"]
        h_df = pd.DataFrame({
            "datetime": pd.to_datetime(hourly["time"]),
            "기온(C)": hourly["temperature_2m"],
            "강수량(mm)": hourly["precipitation"],
            "풍속(m/s)": hourly["wind_speed_10m"],
            "습도(%)": hourly["relative_humidity_2m"],
        })
        current_hour = now_dt.floor("h")
        h_df = h_df[h_df["datetime"] >= current_hour].head(24).copy()

        h_df["월"] = h_df["datetime"].dt.month
        h_df["시간"] = h_df["datetime"].dt.hour
        h_df["요일"] = h_df["datetime"].dt.dayofweek
        h_df["주말여부"] = (h_df["요일"] >= 5).astype(int)
        h_df["예상 전력소비량(kWh)"] = model.predict(h_df[features])
        forecast_df = h_df

    except requests.RequestException as e:
        st.error(f"실시간 날씨 API 호출에 실패했습니다: {e}")
        st.info("인터넷 연결을 확인하거나 왼쪽에서 '🎛️ 수동 시뮬레이션' 모드로 전환해 주세요.")
        st.stop()

else:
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

# 현재 조건 단일 예측
input_df = pd.DataFrame(
    [[temp, rain, wind, humidity, month, hour, day_of_week, is_weekend]],
    columns=features,
)
predicted_kwh = float(model.predict(input_df)[0])

# =====================
# 메인 화면: 핵심 지표 (KPI)
# =====================
st.title("⚡ AI 기반 스마트 전력 소비량 예측 시스템")
st.caption("브라우저 위치(GPS) · 실시간 기상 API 연동 및 시계열 Random Forest 모델 기반 전력 수요 예측 대시보드")

if live_info_text:
    st.info(live_info_text)

improve_rate = ((lr_rmse - rf_rmse) / lr_rmse) * 100 if lr_rmse > 0 else 0.0

col1, col2, col3 = st.columns(3)
col1.metric(
    label="현재 실시간 예상 전력소비량" if mode.startswith("📍") else "시뮬레이션 예상 전력소비량",
    value=f"{predicted_kwh:,.2f} kWh",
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
tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ 향후 24시간 실시간 예측",
    "📈 과거 검증 (실제 vs 예측)",
    "🌡️ 기온-전력 상관관계",
    "🔍 변수 중요도 분석",
])

with tab1:
    if forecast_df is not None:
        peak_row = forecast_df.loc[forecast_df["예상 전력소비량(kWh)"].idxmax()]
        peak_time = peak_row["datetime"].strftime("%m/%d %H:00")
        peak_val = peak_row["예상 전력소비량(kWh)"]

        st.markdown(f"**🔥 향후 24시간 최대 전력 수요 예상 시각:** `{peak_time}` (약 **{peak_val:,.2f} kWh**)")

        fig_24h = go.Figure()
        fig_24h.add_trace(
            go.Scatter(
                x=forecast_df["datetime"],
                y=forecast_df["예상 전력소비량(kWh)"],
                mode="lines+markers",
                name="예상 전력소비량 (kWh)",
                line=dict(color="#00CC96", width=3),
                hovertemplate="<b>%{x|%m/%d %H:00}</b><br>예상 전력: %{y:,.1f} kWh<extra></extra>",
            )
        )
        fig_24h.add_trace(
            go.Scatter(
                x=[peak_row["datetime"]],
                y=[peak_val],
                mode="markers",
                name="피크 예상 시점",
                marker=dict(color="red", size=12, symbol="star"),
            )
        )
        fig_24h.update_layout(
            title=f"{location_name} 기상 예보 기반 향후 24시간 예상 전력 소비 추이",
            xaxis_title="일시",
            yaxis_title="예상 전력 소비량 (kWh)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_24h, use_container_width=True)
    else:
        st.warning("향후 24시간 실시간 예측 그래프는 왼쪽에서 **'📍 내 위치 실시간 날씨'** 모드를 선택하면 표시됩니다.")

with tab2:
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

with tab3:
    fig_scatter = px.scatter(
        scatter_df,
        x="기온(C)",
        y="전력소비량(kWh)",
        color="시간",
        opacity=0.6,
        title="기온과 전력소비량의 관계 (색상: 시간대)",
        color_continuous_scale="Viridis",
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=[temp],
            y=[predicted_kwh],
            mode="markers",
            name="현재 예측 위치",
            marker=dict(color="red", size=14, symbol="star"),
        )
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab4:
    fig_imp = px.bar(
        importance_df,
        x="importance",
        y="feature",
        orientation="h",
        title="모델 예측에 기여한 변수 중요도 (Feature Importance)",
        labels={"importance": "중요도", "feature": "변수"},
    )
    st.plotly_chart(fig_imp, use_container_width=True)