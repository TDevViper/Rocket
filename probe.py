import sys
from stable_baselines3 import PPO
from rocket_env import RocketEnv
m = PPO.load(sys.argv[1], device="cpu")
e = RocketEnv(stage=2); o, _ = e.reset(seed=0)
a, _ = m.predict(o, deterministic=True)
print(f"pad throttle = {(a[0]+1)/2:.2f}   gimbal = {a[1]:+.2f}   (lift-off needs throttle > 0.49)")
