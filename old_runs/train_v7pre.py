import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from rocket_env import GAMMA, RocketEnv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--load", type=str, default=None, help="warm-start from a .zip model")
    ap.add_argument("--p-landing", type=float, default=0.0,
                    help="stage 3 only: fraction of episodes that start in the landing setup")
    ap.add_argument("--x-range", type=float, default=50.0,
                    help="+/- horizontal spawn offset for landing starts (spec: 80)")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--reset-std", type=float, default=None,
                    help="after --load, reset policy log-std (e.g. -0.3) to restore exploration")
    ap.add_argument("--air-start", type=float, default=0.5,
                    help="fraction of ascent episodes that begin already climbing (exploration aid)")
    a = ap.parse_args()

    kw = dict(stage=a.stage, p_landing_start=a.p_landing, x_range=a.x_range, air_start_prob=a.air_start)
    env = make_vec_env(RocketEnv, n_envs=a.envs, env_kwargs=kw, vec_env_cls=SubprocVecEnv)
    eval_kw = dict(kw, p_landing_start=1.0 if a.stage == 3 and a.p_landing > 0 else 0.0, air_start_prob=0.0)
    eval_env = make_vec_env(RocketEnv, n_envs=1, env_kwargs=eval_kw)
    os.makedirs("models", exist_ok=True)

    if a.load:
        model = PPO.load(a.load, env=env, tensorboard_log="runs", device="cpu",
                         custom_objects=dict(ent_coef=a.ent_coef))
        if a.reset_std is not None:
            model.policy.log_std.data.fill_(a.reset_std)
            print(f"policy log_std reset to {a.reset_std}")
    else:
        model = PPO(
            "MlpPolicy", env, verbose=1, device="cpu", tensorboard_log="runs",
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-0.5),
            learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10,
            gamma=GAMMA, gae_lambda=0.95, clip_range=0.2, ent_coef=a.ent_coef,
        )

    cb = EvalCallback(eval_env, best_model_save_path=f"models/stage{a.stage}_best",
                      eval_freq=max(25_000 // a.envs, 1), n_eval_episodes=20, deterministic=True)
    model.learn(a.steps, callback=cb, tb_log_name=f"stage{a.stage}",
                reset_num_timesteps=a.load is None)
    model.save(f"models/stage{a.stage}_final")
    print(f"saved models/stage{a.stage}_final.zip")
