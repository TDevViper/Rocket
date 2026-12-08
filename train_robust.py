import argparse, os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from faults import FaultRandomizer
from rocket_env import GAMMA, RocketEnv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", required=True)
    ap.add_argument("--out", required=True, help="name for saved model, e.g. thr90")
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--p-landing", type=float, default=0.4)
    ap.add_argument("--x-range", type=float, default=80.0)
    ap.add_argument("--thrust-min", type=float, default=0.9)
    ap.add_argument("--p-rcs", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--reset-std", type=float, default=-1.0)
    a = ap.parse_args()

    kw = dict(stage=a.stage, p_landing_start=a.p_landing, x_range=a.x_range)
    wk = dict(thrust_min=a.thrust_min, p_rcs=a.p_rcs)
    env = make_vec_env(RocketEnv, n_envs=a.envs, env_kwargs=kw, wrapper_class=FaultRandomizer,
                       wrapper_kwargs=wk, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(RocketEnv, n_envs=1, env_kwargs=dict(kw, p_landing_start=0.0),
                            wrapper_class=FaultRandomizer, wrapper_kwargs=wk)
    os.makedirs("models", exist_ok=True)

    model = PPO.load(a.load, env=env, tensorboard_log="runs", device="cpu",
                     custom_objects=dict(ent_coef=a.ent_coef, gamma=GAMMA, gae_lambda=0.97))
    if a.reset_std is not None:
        model.policy.log_std.data.fill_(a.reset_std)
        print("policy log_std reset to", a.reset_std)

    cb = EvalCallback(eval_env, best_model_save_path=f"models/{a.out}_best",
                      eval_freq=max(25_000 // a.envs, 1), n_eval_episodes=20, deterministic=True)
    model.learn(a.steps, callback=cb, tb_log_name=a.out, reset_num_timesteps=False)
    model.save(f"models/{a.out}_final")
    print(f"saved models/{a.out}_final.zip")
