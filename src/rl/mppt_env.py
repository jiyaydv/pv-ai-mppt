from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from src.pv.simulator import sample_at_voltage, find_mpp


@dataclass
class EnvConfig:
	min_v: float = 0.0
	max_v: float = 60.0
	step_v: float = 1.0


class MPPTEnv(gym.Env):
	metadata = {"render_modes": []}

	def __init__(self, irradiance_series: np.ndarray, temp_series: np.ndarray, cfg: EnvConfig | None = None):
		super().__init__()
		self.cfg = cfg or EnvConfig()
		self.irr = irradiance_series.astype(float)
		self.temp = temp_series.astype(float)
		self.t = 0
		self.voltage = 30.0
		self.observation_space = gym.spaces.Box(low=np.array([0.0, -40.0, self.cfg.min_v]), high=np.array([1200.0, 85.0, self.cfg.max_v]), dtype=np.float32)
		self.action_space = gym.spaces.Discrete(3)  # -step, 0, +step

	def _observe(self) -> np.ndarray:
		irr = self.irr[self.t]
		tmp = self.temp[self.t]
		return np.array([irr, tmp, self.voltage], dtype=np.float32)

	def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
		if action == 0:
			self.voltage = max(self.cfg.min_v, self.voltage - self.cfg.step_v)
		elif action == 2:
			self.voltage = min(self.cfg.max_v, self.voltage + self.cfg.step_v)
		# action==1 keeps voltage

		irr = self.irr[self.t]
		tmp = self.temp[self.t]
		sample = sample_at_voltage(irr, tmp, self.voltage)
		mpp = find_mpp(irr, tmp)
		reward = float(sample.power_w)
		terminated = False
		self.t += 1
		done = self.t >= len(self.irr)
		truncated = done
		obs = self._observe() if not done else np.array([0, 0, 0], dtype=np.float32)
		info = {"power": sample.power_w, "mpp_power": mpp.power_w}
		return obs, reward, terminated, truncated, info

	def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
		super().reset(seed=seed)
		self.t = 0
		self.voltage = 30.0
		return self._observe(), {}
