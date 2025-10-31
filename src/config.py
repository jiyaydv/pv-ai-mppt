from dataclasses import dataclass


@dataclass
class PVConfig:
	# PV module and system parameters (simplified)
	module_power_w: float = 350.0
	voc_v: float = 45.0
	isc_a: float = 9.8
	vmp_v: float = 36.0
	imp_a: float = 9.3
	series_resistance: float = 0.3
	parallel_resistance: float = 1000.0


@dataclass
class SimulationConfig:
	step_seconds: float = 1.0
	sim_duration_seconds: int = 300
	temp_c_base: float = 25.0
	location_lat: float = 37.7749
	location_lon: float = -122.4194
	tz: str = "Etc/GMT+8"


@dataclass
class MLConfig:
	model_path: str = "models/supervised_mpp.pkl"
	use_tensorflow: bool = False


pv_config = PVConfig()
sim_config = SimulationConfig()
ml_config = MLConfig()
