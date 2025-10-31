from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import RegressorMixin
from joblib import dump, load

from src.config import ml_config


@dataclass
class AIControllerConfig:
	model_path: str = ml_config.model_path
	default_voltage: float = 30.0


class AIMPPTController:
	def __init__(self, cfg: AIControllerConfig | None = None):
		self.cfg = cfg or AIControllerConfig()
		self.model: Optional[RegressorMixin] = None
		self._load_model_if_exists()

	def _load_model_if_exists(self) -> None:
		p = Path(self.cfg.model_path)
		if p.exists():
			self.model = load(p)

	def predict_voltage(self, ghi: float, temp_c: float) -> float:
		if self.model is None:
			return self.cfg.default_voltage
		X = np.array([[ghi, temp_c]], dtype=float)
		v = float(self.model.predict(X)[0])
		return max(0.0, min(60.0, v))

	def fit(self, features: np.ndarray, targets_vmp: np.ndarray) -> None:
		# Simple, fast baseline model
		self.model = RandomForestRegressor(n_estimators=120, random_state=42)
		self.model.fit(features, targets_vmp)
		Path(self.cfg.model_path).parent.mkdir(parents=True, exist_ok=True)
		dump(self.model, self.cfg.model_path)
