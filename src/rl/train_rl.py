from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.rl.mppt_env import MPPTEnv


def make_data(n_steps: int = 2000):
	t = np.arange(n_steps)
	irr = 600 + 300 * np.sin(2 * np.pi * t / max(n_steps, 1))
	irr *= 1.0 - 0.2 * (np.sin(0.05 * t) ** 2)
	tmp = 25 + 3 * np.sin(2 * np.pi * t / (0.7 * n_steps + 1))
	return irr.astype(float), tmp.astype(float)


def main() -> None:
	irr, tmp = make_data(3000)
	def _factory():
		return MPPTEnv(irr, tmp)
	env = DummyVecEnv([_factory])
	model = PPO("MlpPolicy", env, verbose=1)
	model.learn(total_timesteps=50_000)
	out_dir = Path("models/rl")
	out_dir.mkdir(parents=True, exist_ok=True)
	model.save(out_dir / "ppo_mppt.zip")
	print("Saved RL model to", out_dir / "ppo_mppt.zip")


if __name__ == "__main__":
	main()
