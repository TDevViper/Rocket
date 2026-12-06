import argparse, math
from stable_baselines3 import PPO
from rocket_env import RocketEnv

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--stage", type=int, default=1)
ap.add_argument("--episodes", type=int, default=15)
a = ap.parse_args()
env = RocketEnv(stage=a.stage)
model = PPO.load(a.model, device="cpu")
wins = 0
for ep in range(a.episodes):
    obs, _ = env.reset(seed=100 + ep)
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        done = term or trunc
    x, y, vx, vy, th, om, fuel = env.s
    wins += info["is_success"]
    print(f"{(env.message or 'timeout'):13s} t={env.steps*0.04:5.1f}s phase={env.phase} "
          f"x={x:7.1f} y={y:7.1f} vx={vx:6.1f} vy={vy:6.1f} "
          f"tilt={math.degrees(th):6.1f}deg fuel={fuel:5.0f} ymax={env.y_max:5.0f}")
print(f"success {wins}/{a.episodes}")
