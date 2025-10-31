from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.config import pv_config


@dataclass
class PVSample:
	voltage_v: float
	current_a: float
	power_w: float


def iv_curve(irradiance_ghi: float, temp_c: float, num_points: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	# Simplified IV model scaled by irradiance and temperature coefficients
	v_oc = pv_config.voc_v * (irradiance_ghi / 1000.0) * (1 - 0.0023 * (temp_c - 25))
	v_oc = max(v_oc, 1e-3)
	i_sc = pv_config.isc_a * (irradiance_ghi / 1000.0) * (1 + 0.0005 * (25 - temp_c))
	i_sc = max(i_sc, 0.0)
	v = np.linspace(0, v_oc, num_points)
	i = i_sc * (1 - (v / max(v_oc, 1e-3)) ** 1.4) - (v / (pv_config.parallel_resistance + 1e-3))
	i = np.clip(i, 0, None)
	p = v * i
	return v, i, p


def sample_at_voltage(irradiance_ghi: float, temp_c: float, voltage_v: float) -> PVSample:
	v, i, p = iv_curve(irradiance_ghi, temp_c)
	# Nearest voltage point
	idx = int(np.clip(np.searchsorted(v, voltage_v), 0, len(v) - 1))
	return PVSample(voltage_v=float(v[idx]), current_a=float(i[idx]), power_w=float(p[idx]))


def find_mpp(irradiance_ghi: float, temp_c: float) -> PVSample:
	v, i, p = iv_curve(irradiance_ghi, temp_c)
	idx = int(np.argmax(p))
	return PVSample(voltage_v=float(v[idx]), current_a=float(i[idx]), power_w=float(p[idx]))
