# ⚡ AI 기반 스마트 전력 소비량 예측 대시보드

기상 데이터와 시계열 패턴을 결합해 건물의 시간대별 전력 소비량(kWh)을 예측하고, 조건 변화에 따른 예상 전력 수요와 변수 중요도를 시각화하는 웹 대시보드입니다.

<!-- 대시보드 스크린샷을 assets/dashboard.png 경로에 저장하면 아래 이미지가 표시됩니다 -->
<!-- ![Dashboard Preview](assets/dashboard.png) -->

---

## 📌 프로젝트 개요 및 고도화 과정

초기 버전은 기상 변수 4종(기온·강수량·풍속·습도)만을 사용하고 Tkinter 실행 시마다 모델을 재학습하는 단일 스크립트 구조였습니다. 이를 실무형 머신러닝 파이프라인으로 개선하기 위해 다음 세 가지를 리팩토링했습니다.

1. **도메인 기반 전처리 및 시간 피처 엔지니어링**
   - 기상 데이터 특성상 비가 오지 않아 비어 있는 `강수량(mm)` 결측치를 무조건 삭제(`dropna`)하는 대신 `0mm`로 보간해 데이터 손실 및 편향 방지
   - `일시` 컬럼에서 `월`, `시간`, `요일`, `주말여부` 파생 변수를 생성해 출퇴근·업무 시간대 및 평일/주말 전력 사용 패턴 반영
2. **데이터 누수(Data Leakage) 없는 시계열 검증**
   - 무작위 분할(`shuffle=True`) 시 미래 시점 정보가 학습에 섞이는 문제를 해결하기 위해 시간순 정렬 후 `shuffle=False` 분할(8:2) 적용
3. **학습/서빙 분리 및 인터랙티브 웹 대시보드 전환**
   - 모델 학습(`train.py`)과 웹 서빙(`app.py`)을 분리하고 `joblib` 직렬화 및 `@st.cache_resource` 캐싱으로 앱 구동 지연 제거
   - Tkinter 정적 그래프의 날짜 라벨 겹침 문제를 해결하고 Plotly 기반 확대·호버링·변수 중요도 분석 기능 추가

---

## 📊 모델 성능 비교 (건물 1번, 시계열 분할 기준)

| 모델 | 검증 방식 | RMSE (kWh) | 비고 |
| :--- | :--- | :---: | :--- |
| Linear Regression (Baseline) | Time-series Split (`shuffle=False`) | `889.51` | 선형 기준 모델 |
| **Random Forest Regressor** | Time-series Split (`shuffle=False`) | **`304.38`** | **기준 모델 대비 오차 65.8% 감소 (`-585.13`)** |

---

## 🛠️ 기술 스택

- **Language:** Python 3
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Dashboard & Visualization:** `Streamlit`, `Plotly`

---

## 📂 폴더 구조

```text
.
├── train.py                    # 전처리, 피처 엔지니어링, 시계열 검증 및 모델 번들 저장
├── app.py                      # Streamlit + Plotly 인터랙티브 예측 대시보드
├── power_model_bundle.joblib   # 학습된 모델 및 시각화용 데이터 번들 (train.py 실행 시 생성)
├── requirements.txt            # 의존성 패키지 목록
└── README.md