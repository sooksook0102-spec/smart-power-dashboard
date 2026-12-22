import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# 1. 데이터 로드 및 건물 1번 필터링
data = pd.read_csv("train.csv")
data = data[data["건물번호"] == 1].copy()

use_cols = [
    "일시",
    "기온(C)",
    "강수량(mm)",
    "풍속(m/s)",
    "습도(%)",
    "전력소비량(kWh)",
]
data = data[use_cols]

# 2. 결측치 처리: 강수량 NaN은 비가 오지 않은 상태(0mm)로 대체 후 나머지 결측 제거
data["강수량(mm)"] = data["강수량(mm)"].fillna(0)
data = data.dropna().copy()

# 3. 시간 파싱 및 시계열 정렬 (시계열 분할 전 필수)
data["datetime"] = pd.to_datetime(data["일시"], format="%Y%m%d %H")
data = data.sort_values("datetime").reset_index(drop=True)

# 4. 파생 변수(시간·요일·주말) 생성
data["월"] = data["datetime"].dt.month
data["시간"] = data["datetime"].dt.hour
data["요일"] = data["datetime"].dt.dayofweek  # 0:월 ~ 6:일
data["주말여부"] = (data["요일"] >= 5).astype(int)

FEATURES = [
    "기온(C)",
    "강수량(mm)",
    "풍속(m/s)",
    "습도(%)",
    "월",
    "시간",
    "요일",
    "주말여부",
]

X = data[FEATURES]
y = data["전력소비량(kWh)"]
dt_series = data["datetime"]

# 5. 시계열 분할 (데이터 누수 방지를 위해 shuffle=False)
X_train, X_test, y_train, y_test, dt_train, dt_test = train_test_split(
    X, y, dt_series, test_size=0.2, shuffle=False
)

# 6. 기준 모델(Linear Regression) vs 메인 모델(Random Forest) 학습 및 평가
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_pred)))

# 7. 대시보드 시각화용 데이터 및 모델 번들 저장
graph_df = pd.DataFrame({
    "datetime": dt_test.values,
    "real": y_test.values,
    "pred": rf_pred,
})

scatter_df = data[["기온(C)", "전력소비량(kWh)", "시간"]].copy()

importance_df = (
    pd.DataFrame({
        "feature": FEATURES,
        "importance": rf_model.feature_importances_,
    })
    .sort_values("importance", ascending=True)
)

bundle = {
    "model": rf_model,
    "features": FEATURES,
    "lr_rmse": lr_rmse,
    "rf_rmse": rf_rmse,
    "graph_df": graph_df,
    "scatter_df": scatter_df,
    "importance_df": importance_df,
}

joblib.dump(bundle, "power_model_bundle.joblib", compress=3)

print(f"학습 완료 | Linear RMSE: {lr_rmse:.2f} -> RF RMSE: {rf_rmse:.2f}")
print("모델 번들이 'power_model_bundle.joblib'에 저장되었습니다.")