import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import streamlit as st

st.set_page_config(page_title="Sistem Cerdas Termal Ruangan", layout="wide")
st.title(
    "🌡️ Dashboard AI: Prediksi Kenyamanan Termal & Rekomendasi Ventilasi"
)
st.write(
    "Tugas Akhir Semester BD002 - Artificial Intelligence | Magister Sains"
    " Data FSM UKSW"
)


# 1. Data Sensor (Simulasi / Upload CSV)
@st.cache_data
def load_data():
  np.random.seed(42)
  n_samples = 2000
  time_idx = pd.date_range("2026-11-01", periods=n_samples, freq="5min")
  hour = time_idx.hour
  cahaya = np.maximum(
      0, 600 * np.sin((hour - 6) * np.pi / 12) + np.random.normal(0, 30, n_samples)
  )
  suhu = (
      24
      + 4 * np.sin((hour - 8) * np.pi / 12)
      + 0.002 * cahaya
      + np.random.normal(0, 0.3, n_samples)
  )
  kelembaban = (
      75
      - 15 * np.sin((hour - 8) * np.pi / 12)
      + np.random.normal(0, 1.5, n_samples)
  )
  df = pd.DataFrame({
      "timestamp": time_idx,
      "suhu": suhu,
      "kelembaban": kelembaban,
      "cahaya": cahaya,
  })
  df["hour"] = df["timestamp"].dt.hour
  df["suhu_lag1"] = df["suhu"].shift(1)
  df["suhu_lag2"] = df["suhu"].shift(2)
  df["target_suhu_30m"] = df["suhu"].shift(-6)
  return df.dropna().reset_index(drop=True)


df = load_data()

# 2. Pelatihan Model
features = ["suhu", "suhu_lag1", "suhu_lag2", "kelembaban", "cahaya", "hour"]
X, y = df[features], df["target_suhu_30m"]
split = int(len(df) * 0.8)
X_train, X_test, y_train, y_test = (
    X.iloc[:split],
    X.iloc[split:],
    y.iloc[:split],
    y.iloc[split:],
)

ridge = Ridge(alpha=1.0).fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42).fit(
    X_train, y_train
)
pred_ridge = ridge.predict(X_test)
pred_rf = rf.predict(X_test)

# 3. Simulasi Input Sensor Real-time di Sidebar
st.sidebar.header("🎛️ Simulasi Input Sensor")
in_suhu = st.sidebar.slider("Suhu Saat Ini (°C)", 18.0, 35.0, 26.2)
in_kelembaban = st.sidebar.slider("Kelembaban (%)", 30.0, 95.0, 55.0)
in_cahaya = st.sidebar.slider("Intensitas Cahaya (lux)", 0.0, 800.0, 520.0)
in_jam = st.sidebar.slider("Jam Observasi", 0, 23, 13)

input_df = pd.DataFrame(
    [[in_suhu, in_suhu - 0.1, in_suhu - 0.2, in_kelembaban, in_cahaya, in_jam]],
    columns=features,
)
pred_30m = rf.predict(input_df)[0]

# 4. Intelligent Agent Decision
if pred_30m > 26.5 and in_cahaya > 300:
  keputusan = (
      "❄️ AKTIFKAN AC (23°C) + TUTUP TIRAI: Prediksi panas tinggi & radiasi"
      " cahaya berlebih."
  )
  status = "error"
elif pred_30m > 26.5 and in_kelembaban <= 60:
  keputusan = (
      "🌬️ BUKA VENTILASI / EXHAUST FAN: Suhu meningkat namun udara relatif"
      " kering."
  )
  status = "warning"
elif in_kelembaban > 75:
  keputusan = (
      "💧 AKTIFKAN MODE DRY / DEHUMIDIFIER: Kelembaban tinggi berisiko memicu"
      " pengap."
  )
  status = "warning"
elif pred_30m < 21.5:
  keputusan = (
      "🔌 MATIKAN AC / HEMAT ENERGI: Suhu diprediksi terlalu dingin di bawah"
      " ambang nyaman."
  )
  status = "info"
else:
  keputusan = (
      "✅ PERTAHANKAN KONDISI (STANDBY): Kondisi termal diprediksi optimal."
  )
  status = "success"

col1, col2, col3 = st.columns(3)
col1.metric("Suhu Saat Ini", f"{in_suhu:.1f} °C")
col2.metric(
    "Prediksi Suhu (+30 Menit)",
    f"{pred_30m:.2f} °C",
    f"{pred_30m - in_suhu:+.2f} °C",
)
col3.metric("Kelembaban & Cahaya", f"{in_kelembaban:.0f}% | {in_cahaya:.0f} lux")

st.subheader("🤖 Keputusan Intelligent Agent")
getattr(st, status)(keputusan)

# 5. Evaluasi & Grafik
st.subheader("📊 Perbandingan Performa Model AI")
c1, c2 = st.columns(2)
c1.info(
    "**Baseline (Ridge Regression)**\n\nMAE:"
    f" {mean_absolute_error(y_test, pred_ridge):.4f} °C | RMSE:"
    f" {np.sqrt(mean_squared_error(y_test, pred_ridge)):.4f} °C | R²:"
    f" {r2_score(y_test, pred_ridge):.4f}"
)
c2.success(
    "**Main Model (Random Forest)**\n\nMAE:"
    f" {mean_absolute_error(y_test, pred_rf):.4f} °C | RMSE:"
    f" {np.sqrt(mean_squared_error(y_test, pred_rf)):.4f} °C | R²:"
    f" {r2_score(y_test, pred_rf):.4f}"
)

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(y_test.values[:100], label="Suhu Aktual (°C)", color="blue")
ax.plot(
    pred_rf[:100],
    label="Prediksi Random Forest (°C)",
    color="red",
    linestyle="--",
)
ax.set_title("Perbandingan Suhu Aktual vs Prediksi AI (30 Menit ke Depan)")
ax.set_ylabel("Suhu (°C)")
ax.legend()
ax.grid(True)
st.pyplot(fig)