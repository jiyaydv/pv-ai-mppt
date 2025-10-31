from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterator, Tuple

import numpy as np

try:
	import pvlib
	from pvlib.location import Location
	_PVLIB_AVAILABLE = True
except Exception:  # pragma: no cover
	_PVLIB_AVAILABLE = False


@dataclass
class WeatherPoint:
	timestamp: datetime
	ghi: float  # W/m^2
	temp_c: float


def synthetic_profile(start: datetime, seconds: int, step: float, base_temp: float) -> Iterator[WeatherPoint]:
	t = np.arange(0, seconds, step)
	# Irradiance: smooth day-like curve with passing cloud dips
	ghi = 800 * np.clip(np.sin(2 * np.pi * (t / max(seconds, 1))), 0, None)
	cloud = 1.0 - 0.3 * (np.sin(0.05 * t) ** 2)
	ghi *= cloud
	# Temperature: small drift
	temp = base_temp + 2.0 * np.sin(2 * np.pi * (t / (seconds * 0.8 + 1)))
	for i, ts in enumerate(t):
		yield WeatherPoint(timestamp=start + timedelta(seconds=float(ts)), ghi=float(ghi[i]), temp_c=float(temp[i]))


def clearsky_profile(lat: float, lon: float, tz: str, start: datetime, seconds: int, step: float, base_temp: float) -> Iterator[WeatherPoint]:
	if not _PVLIB_AVAILABLE:
		yield from synthetic_profile(start, seconds, step, base_temp)
		return
	location = Location(latitude=lat, longitude=lon, tz=tz)
	index = pvlib.timeseries._helpers._validate_index(pd=None, times=None)  # silence linters
	# Build time index manually to avoid heavy dependencies
	times = [start + timedelta(seconds=i) for i in range(0, seconds, int(step))]
	cs = location.get_clearsky(times)
	ghi_series = cs["ghi"].to_numpy()
	for i, ts in enumerate(times):
		temp = base_temp + 2.0  # simple constant temp
		yield WeatherPoint(timestamp=ts, ghi=float(ghi_series[i]), temp_c=float(temp))


def weather_stream(lat: float, lon: float, tz: str, start: datetime, seconds: int, step: float, base_temp: float) -> Iterator[WeatherPoint]:
	if _PVLIB_AVAILABLE:
		return clearsky_profile(lat, lon, tz, start, seconds, step, base_temp)
	return synthetic_profile(start, seconds, step, base_temp)
