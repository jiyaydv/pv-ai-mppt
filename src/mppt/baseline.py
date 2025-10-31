from __future__ import annotations

from dataclasses import dataclass


@dataclass
class POConfig:
	step_v: float = 0.5
	min_v: float = 0.0
	max_v: float = 60.0


class PerturbAndObserve:
	def __init__(self, cfg: POConfig | None = None):
		self.cfg = cfg or POConfig()
		self.prev_power = None
		self.prev_voltage = None
		self.direction = 1.0

	def step(self, voltage_v: float, power_w: float) -> float:
		if self.prev_power is None:
			self.prev_power = power_w
			self.prev_voltage = voltage_v
			return min(max(voltage_v + self.cfg.step_v, self.cfg.min_v), self.cfg.max_v)

		if power_w > self.prev_power:
			# keep direction
			new_v = voltage_v + self.direction * self.cfg.step_v
		else:
			# reverse direction
			self.direction *= -1.0
			new_v = voltage_v + self.direction * self.cfg.step_v

		self.prev_power = power_w
		self.prev_voltage = voltage_v
		return float(min(max(new_v, self.cfg.min_v), self.cfg.max_v))


@dataclass
class INCConfig:
	step_v: float = 0.5
	min_v: float = 0.0
	max_v: float = 60.0
	epsilon: float = 1e-3


class IncrementalConductance:
	def __init__(self, cfg: INCConfig | None = None):
		self.cfg = cfg or INCConfig()
		self.prev_v = None
		self.prev_i = None

	def step(self, voltage_v: float, current_a: float) -> float:
		if self.prev_v is None:
			self.prev_v = voltage_v
			self.prev_i = current_a
			return min(max(voltage_v + self.cfg.step_v, self.cfg.min_v), self.cfg.max_v)

		dv = voltage_v - self.prev_v
		di = current_a - self.prev_i

		if abs(dv) < self.cfg.epsilon:
			new_v = voltage_v + (self.cfg.step_v if di > 0 else -self.cfg.step_v)
		else:
			didv = di / dv
			g = current_a / max(voltage_v, self.cfg.epsilon)
			if abs(didv + g) < self.cfg.epsilon:
				new_v = voltage_v  # at MPP
			elif didv + g > 0:
				new_v = voltage_v + self.cfg.step_v
			else:
				new_v = voltage_v - self.cfg.step_v

		self.prev_v = voltage_v
		self.prev_i = current_a
		return float(min(max(new_v, self.cfg.min_v), self.cfg.max_v))
