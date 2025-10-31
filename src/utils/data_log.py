from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any
import csv


@dataclass
class LogRow:
	t: float
	irradiance_ghi: float
	temp_c: float
	voltage_po: float
	power_po: float
	voltage_inc: float
	power_inc: float
	voltage_ai: float
	power_ai: float
	vmp: float
	power_mpp: float


class RunLogger:
	def __init__(self, out_path: Path):
		self.out_path = out_path
		self._rows: List[LogRow] = []
		self.out_path.parent.mkdir(parents=True, exist_ok=True)

	def append(self, row: LogRow) -> None:
		self._rows.append(row)

	def save(self) -> None:
		if not self._rows:
			return
		with self.out_path.open("w", newline="") as f:
			writer = csv.DictWriter(f, fieldnames=list(asdict(self._rows[0]).keys()))
			writer.writeheader()
			for r in self._rows:
				writer.writerow(asdict(r))
