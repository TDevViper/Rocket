import argparse, collections, inspect
import numpy as np
from stable_baselines3 import PPO
from rocket_env import RocketEnv

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--stage", type=int, default=3)
ap.add_argument("--episodes", type=int, default=50)
ap.add_argument("--wind", choices=["on", "off"], default="on")
ap.add_argument("--launch-assist", type=float, default=None)
a = ap.parse_args()

sig = inspect.signature(RocketEnv.__init__).parameters
kw = dict(stage=a.stage)
if "wind_enabled" in sig:
    kw["wind_enabled"] = (a.wind == "on")
if a.launch_assist is not None and "launch_assist_alt" in sig:
    kw["launch_assist_alt"] = a.launch_assist
env = RocketEnv(**kw)
model = PPO.load(a.model, device="cpu")

res = collections.Counter(); apo, spd, off, fuel = [], [], [], []
for ep in range(a.episodes):
    obs, _ = env.reset(seed=5000 + ep)
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(act)
        done = te or tr
    res[env.message or "timeout"] += 1
    apo.append(env.y_max)
    if env.message == "LANDED":
        spd.append(info["landing_speed"]); off.append(abs(env.s[0])); fuel.append(env.s[6])
n = a.episodes
print(f"wind={a.wind:3s} assist={a.launch_assist}  ->  success {100*res['LANDED']/n:5.1f}%  outcomes {dict(res)}")
print(f"      apogee mean {np.mean(apo):.0f} m (std {np.std(apo):.0f})", end="")
if spd:
    print(f" | landed: {np.mean(spd):.2f} m/s, {np.mean(off):.1f} m off-centre, {np.mean(fuel):.0f} kg fuel")
else:
    print()
