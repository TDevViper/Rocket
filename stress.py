import argparse, collections
import numpy as np
from stable_baselines3 import PPO
from rocket_env import RocketEnv

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--episodes", type=int, default=30)
a = ap.parse_args()
model = PPO.load(a.model, device="cpu")

SCEN = [
    ("nominal",            1, {}),
    ("wind +12 steady",    3, {"wind_override": 12.0}),
    ("wind -12 steady",    3, {"wind_override": -12.0}),
    ("gusts x3",           3, {"gust_amp": 15.0}),
    ("thrust 90%",         3, {"thrust_scale": 0.9}),
    ("thrust 80%",         3, {"thrust_scale": 0.8}),
    ("RCS failed",         3, {"rcs_failed": True}),
    ("landing-only + wind", 1, {"wind_override": 12.0}),
]
if True:
    SCEN[0] = ("nominal", 3, {})

for name, stage, st in SCEN:
    env = RocketEnv(stage=stage)
    missing = [k for k in st if not (hasattr(env, k) or hasattr(env.p, k))]
    if missing:
        print(f"{name:20s} SKIPPED (env has no {missing})"); continue
    res = collections.Counter(); apo = []; spd = []
    for ep in range(a.episodes):
        for k, v in st.items():                       # settings read inside reset()
            if k in ("wind_override",): setattr(env, k, v)
            if k == "gust_amp": env.p.gust_amp = v
        obs, _ = env.reset(seed=7000 + ep)
        for k, v in st.items():                       # settings that reset() may overwrite
            if k in ("thrust_scale", "rcs_failed"): setattr(env, k, v)
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(act)
            done = te or tr
        res[env.message or "timeout"] += 1
        apo.append(env.y_max)
        if env.message == "LANDED": spd.append(info["landing_speed"])
        env.wind_override = None
    n = a.episodes
    extra = f" landed at {np.mean(spd):.2f} m/s" if spd else ""
    print(f"{name:20s} success {100*res['LANDED']/n:5.1f}%  {dict(res)}  apogee {np.mean(apo):.0f} m{extra}")
