import argparse

from stable_baselines3 import PPO

from rocket_env import RocketEnv

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--stage", type=int, default=3)
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--no-render", action="store_true")
a = ap.parse_args()

env = RocketEnv(stage=a.stage, render_mode=None if a.no_render else "human")
model = PPO.load(a.model, device="cpu")
wins = 0
for ep in range(a.episodes):
    obs, _ = env.reset()
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        env.render()
        done = term or trunc
    wins += info["is_success"]
    print(f"ep {ep}: {env.message or 'timeout'}  fuel_left={info['fuel']:.0f}")
print(f"success {wins}/{a.episodes}")
