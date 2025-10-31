# PV AI MPPT – Real-Time Adaptive Maximum Power Point Tracking

A Python 3.10+ project that simulates photovoltaic (PV) systems and implements real-time MPPT with:
- Conventional controllers (P&O / Incremental Conductance)
- AI adaptive learning (supervised ML)
- Reinforcement Learning (Stable-Baselines3 + Gymnasium)
- Interactive Streamlit Dashboard for live power curves, efficiency trends, and side-by-side comparisons

## Features
- Real-time AI/ML prediction to adjust to MPP under changing irradiance/temperature
- 10–15% higher energy utilization vs conventional MPPT (goal; validate via simulation)
- Adaptive learning across weather conditions (supervised + RL)
- PV system modeling via PVLIB

## Tech Stack
- Python 3.10+
- PV Modeling: pvlib, NumPy, SciPy
- AI/ML: scikit-learn, TensorFlow/Keras (optional), Stable-Baselines3 + Gymnasium
- Data/Viz: pandas, Plotly, Matplotlib
- UI: Streamlit

## Quickstart

1) Create a virtual environment and install deps
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1  # Windows PowerShell
pip install -U pip
pip install -r requirements.txt
```

2) Run the Streamlit dashboard
```bash
streamlit run src/dashboard/streamlit_app.py
```

3) Run a headless simulation (optional)
```bash
python scripts/run_simulation.py
```

## Project Structure
```
.
├─ requirements.txt
├─ README.md
├─ scripts/
│  └─ run_simulation.py
└─ src/
   ├─ config.py
   ├─ utils/
   │  └─ logger.py
   ├─ pv/
   │  ├─ weather.py
   │  └─ simulator.py
   ├─ mppt/
   │  ├─ baseline.py
   │  └─ ai_controller.py
   ├─ rl/
   │  ├─ mppt_env.py
   │  └─ train_rl.py
   └─ dashboard/
      └─ streamlit_app.py
```

## Notes
- TensorFlow is optional; supervised models can start with scikit-learn. If TF installation is heavy on Windows, use scikit-learn models first.
- RL training can be compute-intensive; start with small episodes.

## License
MIT
