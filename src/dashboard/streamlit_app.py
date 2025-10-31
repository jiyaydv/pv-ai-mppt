import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import streamlit as st
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import sim_config
from src.pv.simulator import sample_at_voltage, find_mpp
from src.mppt.baseline import PerturbAndObserve, IncrementalConductance
from src.mppt.ai_controller import AIMPPTController
from src.utils.data_log import RunLogger, LogRow


st.set_page_config(page_title="PV AI MPPT", layout="wide")
st.title("PV AI MPPT – Real-Time Dashboard")

col1, col2, col3 = st.columns(3)
with col1:
	steps = st.number_input("Simulation Duration (s)", min_value=30, max_value=3600, value=300, step=10)
with col2:
	step_s = st.number_input("Step (s)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
with col3:
	base_temp = st.number_input("Base Temp (°C)", min_value=-20.0, max_value=60.0, value=25.0, step=1.0)

c1, c2 = st.columns(2)
with c1:
	start_button = st.button("Start Simulation", type="primary")
with c2:
	log_checkbox = st.checkbox("Log results to CSV", value=False)

st.divider()
train_col1, train_col2 = st.columns([1, 3])
with train_col1:
	train_button = st.button("Train Supervised AI Model")
with train_col2:
	st.caption("Trains (GHI, Temp) → Vmp on a generated dataset and saves the model.")

placeholder = st.empty()

ai = AIMPPTController()
po = PerturbAndObserve()
inc = IncrementalConductance()

if train_button:
	from scripts.train_supervised import generate_dataset
	X, y = generate_dataset()
	ai.fit(X, y)
	st.success(f"Trained and saved model → {ai.cfg.model_path}")

if start_button:
	power_logs = []
	voltage_logs = []
	logger = None
	if log_checkbox:
		out_dir = Path("data/streamlit_runs")
		out_dir.mkdir(parents=True, exist_ok=True)
		logger = RunLogger(out_dir / f"ui_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

	t = np.arange(0, int(steps), step_s)
	ghi = 800 * np.clip(np.sin(2 * np.pi * (t / max(steps, 1))), 0, None)
	ghi *= (1.0 - 0.3 * (np.sin(0.05 * t) ** 2))
	temp = base_temp + 2.0 * np.sin(2 * np.pi * (t / (steps * 0.8 + 1)))

	v_po, v_inc, v_ai = 30.0, 30.0, 30.0

	for k in range(len(t)):
		irr = float(ghi[k])
		tmp = float(temp[k])

		# Baseline controllers step
		s_po = sample_at_voltage(irr, tmp, v_po)
		v_po = po.step(s_po.voltage_v, s_po.power_w)

		s_inc = sample_at_voltage(irr, tmp, v_inc)
		v_inc = inc.step(s_inc.voltage_v, s_inc.current_a)

		# AI controller predicts directly
		v_ai = ai.predict_voltage(irr, tmp)
		s_ai = sample_at_voltage(irr, tmp, v_ai)

		mpp = find_mpp(irr, tmp)

		power_logs.append({
			"t": k * step_s,
			"PO": s_po.power_w,
			"INC": s_inc.power_w,
			"AI": s_ai.power_w,
			"MPP": mpp.power_w,
		})
		voltage_logs.append({
			"t": k * step_s,
			"PO": v_po,
			"INC": v_inc,
			"AI": v_ai,
			"Vmp": mpp.voltage_v,
		})

		if logger is not None:
			logger.append(LogRow(
				t=float(k * step_s),
				irradiance_ghi=irr,
				temp_c=tmp,
				voltage_po=v_po,
				power_po=s_po.power_w,
				voltage_inc=v_inc,
				power_inc=s_inc.power_w,
				voltage_ai=v_ai,
				power_ai=s_ai.power_w,
				vmp=mpp.voltage_v,
				power_mpp=mpp.power_w,
			))

		df_p = pd.DataFrame(power_logs)
		df_v = pd.DataFrame(voltage_logs)

		with placeholder.container():
			c1, c2 = st.columns(2)
			with c1:
				st.subheader("Power Curves (W)")
				fig_p = go.Figure()
				for key, color in [("PO", "#1f77b4"), ("INC", "#ff7f0e"), ("AI", "#2ca02c"), ("MPP", "#d62728")]:
					fig_p.add_trace(go.Scatter(x=df_p["t"], y=df_p[key], mode="lines", name=key, line=dict(color=color)))
				fig_p.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
				st.plotly_chart(fig_p, use_container_width=True)

			with c2:
				st.subheader("Voltage Tracking (V)")
				fig_v = go.Figure()
				for key, color in [("PO", "#1f77b4"), ("INC", "#ff7f0e"), ("AI", "#2ca02c"), ("Vmp", "#d62728")]:
					fig_v.add_trace(go.Scatter(x=df_v["t"], y=df_v[key], mode="lines", name=key, line=dict(color=color)))
				fig_v.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
				st.plotly_chart(fig_v, use_container_width=True)

			st.subheader("Summary")
			sum_df = df_p.tail(1)
			st.write({
				"PO": float(sum_df["PO"].values[0]),
				"INC": float(sum_df["INC"].values[0]),
				"AI": float(sum_df["AI"].values[0]),
				"MPP": float(sum_df["MPP"].values[0]),
			})

		# simple visualization cadence
		time.sleep(0.05)

	if logger is not None:
		logger.save()
		st.success(f"Saved log to {logger.out_path}")
