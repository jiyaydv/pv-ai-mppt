from __future__ import annotations

import numpy as np
from pathlib import Path
from datetime import datetime

from src.pv.simulator import sample_at_voltage, find_mpp
from src.mppt.baseline import PerturbAndObserve, IncrementalConductance
from src.mppt.ai_controller import AIMPPTController
from src.utils.data_log import RunLogger, LogRow


def main() -> None:
	steps = 600
	step_s = 1.0
	t = np.arange(0, int(steps), step_s)
	ghi = 800 * np.clip(np.sin(2 * np.pi * (t / max(steps, 1))), 0, None)
	ghi *= (1.0 - 0.3 * (np.sin(0.05 * t) ** 2))
	temp = 25.0 + 2.0 * np.sin(2 * np.pi * (t / (steps * 0.8 + 1)))

	ai = AIMPPTController()
	po = PerturbAndObserve()
	inc = IncrementalConductance()

	v_po, v_inc, v_ai = 30.0, 30.0, 30.0
	energy = {"PO": 0.0, "INC": 0.0, "AI": 0.0, "MPP": 0.0}

	out_dir = Path("data/runs")
	out_dir.mkdir(parents=True, exist_ok=True)
	logger = RunLogger(out_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

	for k in range(len(t)):
		irr = float(ghi[k])
		tmp = float(temp[k])

		s_po = sample_at_voltage(irr, tmp, v_po)
		v_po = po.step(s_po.voltage_v, s_po.power_w)
		s_inc = sample_at_voltage(irr, tmp, v_inc)
		v_inc = inc.step(s_inc.voltage_v, s_inc.current_a)
		v_ai = ai.predict_voltage(irr, tmp)
		s_ai = sample_at_voltage(irr, tmp, v_ai)
		mpp = find_mpp(irr, tmp)

		energy["PO"] += s_po.power_w * step_s
		energy["INC"] += s_inc.power_w * step_s
		energy["AI"] += s_ai.power_w * step_s
		energy["MPP"] += mpp.power_w * step_s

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

	logger.save()
	print("Saved log to", logger.out_path)
	print("Energy over", steps, "seconds (J):", energy)
	for k, v in energy.items():
		print(f"{k}: {v/3600:.2f} Wh")


if __name__ == "__main__":
	main()
