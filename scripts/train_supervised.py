from __future__ import annotations

from pathlib import Path
import numpy as np

from src.mppt.ai_controller import AIMPPTController
from src.pv.simulator import find_mpp


def generate_dataset(num_irr: int = 25, num_tmp: int = 21):
	irr_levels = np.linspace(50, 1000, num_irr)  # W/m^2
	tmp_levels = np.linspace(-10, 60, num_tmp)   # °C
	X = []
	y = []
	for ghi in irr_levels:
		for tmp in tmp_levels:
			s = find_mpp(float(ghi), float(tmp))
			X.append([float(ghi), float(tmp)])
			y.append(float(s.voltage_v))
	X = np.array(X, dtype=float)
	y = np.array(y, dtype=float)
	return X, y


def main() -> None:
	X, y = generate_dataset()
	ctrl = AIMPPTController()
	ctrl.fit(X, y)
	print("Saved supervised model to", ctrl.cfg.model_path)


if __name__ == "__main__":
	main()
