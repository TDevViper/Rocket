import gymnasium as gym

class FaultRandomizer(gym.Wrapper):
    """Per-episode engine degradation and RCS failure (set right after reset)."""
    def __init__(self, env, thrust_min=1.0, p_rcs=0.0):
        super().__init__(env)
        self.thrust_min, self.p_rcs = thrust_min, p_rcs

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        u = self.env.unwrapped
        g = u.np_random
        u.thrust_scale = float(g.uniform(self.thrust_min, 1.0)) if self.thrust_min < 1.0 else 1.0
        u.rcs_failed = bool(g.random() < self.p_rcs)
        return obs, info
