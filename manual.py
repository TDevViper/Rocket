"""Fly it yourself.  W/S throttle up/down, SPACE engine cut, <-/-> tilt, R reset."""
import numpy as np
import pygame

from rocket_env import RocketEnv

env = RocketEnv(stage=3, render_mode="human", free_flight=True)
env.reset()
env.render()
throttle = 0.0
step_dt = env.p.dt * env.p.action_repeat
while True:
    k = pygame.key.get_pressed()
    throttle += (int(k[pygame.K_w] or k[pygame.K_UP]) - int(k[pygame.K_s] or k[pygame.K_DOWN])) * 1.5 * step_dt
    throttle = float(np.clip(throttle, 0, 1))
    if k[pygame.K_SPACE]:
        throttle = 0.0
    gim = int(k[pygame.K_LEFT]) - int(k[pygame.K_RIGHT])   # RIGHT arrow = nose tilts right
    _, _, term, trunc, info = env.step(np.array([2 * throttle - 1, gim], dtype=np.float32))
    env.render()
    if term or trunc or k[pygame.K_r]:
        print(env.message or "timeout", info)
        pygame.time.wait(1500)
        env.reset()
        throttle = 0.0
