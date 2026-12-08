"""2D rocket RTLS physics + Gymnasium environment (v2: anti-stalling rewards)."""
import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

GAMMA = 0.995          # shared by the env's reward shaping and PPO
REWARD_SCALE = 0.1     # keeps returns O(10) so the value net learns easily


@dataclass
class Params:
    g: float = 9.81
    dt: float = 0.02            # physics step
    action_repeat: int = 2      # policy acts every 0.04 s
    m_dry: float = 1000.0       # kg
    fuel_max: float = 500.0     # kg
    f_max: float = 30000.0      # N   (TWR ~2.0 at full tank)
    isp: float = 200.0          # s   -> sets burn rate
    height: float = 10.0        # m
    c_d: float = 0.1            # N/(m/s)^2 axial drag
    c_d_side: float = 1.5       # N/(m/s)^2 lateral drag / wind cross-section
    ang_damp: float = 0.15      # 1/s aerodynamic rotational damping
    scale_height: float = 2500.0  # m   atmospheric density scale height
    cp_offset: float = -1.2     # m   center of pressure relative to COM (<0 = below COM)
    wind_max: float = 12.0      # m/s max steady horizontal wind at altitude
    gust_amp: float = 5.0       # m/s turbulent gust std scale
    gimbal_max: float = math.radians(15.0)
    min_throttle: float = 0.35  # minimum throttle when engine is lit (0 below cutoff)
    tau_thr: float = 0.15       # s   engine throttle spool-up/down lag (0 = instant)
    gimbal_rate: float = math.radians(90.0)  # rad/s max TVC gimbal slew rate
    rcs_torque: float = 3500.0  # N*m cold-gas RCS pitch torque when main engine is off
    target_alt: float = 400.0
    fuel_reserve: float = 220.0  # kg wanted left at apogee for the landing burn

    @property
    def k_burn(self):           # kg/s at full throttle
        return self.f_max / (self.isp * 9.80665)

    @property
    def l_arm(self):            # COM -> engine
        return self.height / 2.0


def physics_step(s, throttle, gimbal, p, wind_x=0.0, thrust_scale=1.0, rcs_enabled=True):
    """s = [x, y, vx, vy, theta, omega, fuel]; theta > 0 = nose toward +x."""
    x, y, vx, vy, th, om, fuel = s
    m = p.m_dry + fuel
    thr = throttle * max(0.0, thrust_scale) if fuel > 0.0 else 0.0
    burn = p.k_burn * thr * p.dt
    if burn > fuel:                       # tank runs dry mid-step
        thr *= fuel / burn
        burn = fuel
    F = p.f_max * thr
    ang = th + gimbal
    rho_rel = math.exp(-max(y, 0.0) / p.scale_height) if p.scale_height > 0 else 1.0
    v_rel_x = vx - wind_x
    v_perp = v_rel_x * math.cos(th) - vy * math.sin(th)
    f_aero_perp = -rho_rel * p.c_d_side * abs(v_perp) * v_perp
    ax = (F * math.sin(ang) - rho_rel * p.c_d_side * abs(v_rel_x) * v_rel_x) / m
    ay = (F * math.cos(ang) - rho_rel * p.c_d * abs(vy) * vy) / m - p.g
    inertia = m * p.height ** 2 / 12.0    # slender rod about its centre
    rcs = (-p.rcs_torque * (gimbal / p.gimbal_max) * max(0.0, 1.0 - thr)) if (rcs_enabled and p.gimbal_max > 0) else 0.0
    alpha = (-F * math.sin(gimbal) * p.l_arm + f_aero_perp * p.cp_offset + rcs) / inertia - rho_rel * p.ang_damp * om
    vx += ax * p.dt
    vy += ay * p.dt
    om += alpha * p.dt
    x += vx * p.dt
    y += vy * p.dt
    th += om * p.dt
    return np.array([x, y, vx, vy, th, om, fuel - burn], dtype=np.float64)


class RocketEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 25}

    def __init__(self, stage=3, render_mode=None, p_landing_start=0.0,
                 params=None, x_range=80.0, air_start_prob=0.0,
                 launch_assist_alt=0.0, wind_enabled=True, free_flight=False):
        super().__init__()
        assert stage in (1, 2, 3)
        self.stage = stage
        self.render_mode = render_mode
        self.p_landing = p_landing_start
        self.x_range = x_range            # +/- horizontal spawn offset for landing starts
        self.air_start_prob = air_start_prob   # exploration starts: already climbing (training only)
        self.launch_assist_alt = launch_assist_alt   # launch sequencer: forced full thrust below this height (0 = off)
        self.wind_enabled = wind_enabled
        self.free_flight = free_flight
        self.p = params or Params()
        self._default_g = self.p.g
        self._default_gust_amp = self.p.gust_amp
        self.wind_override = None       # float or None (None = randomized per episode)
        self.thrust_scale = 1.0         # 0.0..1.0 live thrust cap
        self.engine_failed = False      # live fault: main engine cutout
        self.rcs_failed = False         # live fault: cold-gas RCS offline
        self.gimbal_failed = False      # live fault: TVC nozzle jammed
        self.max_steps = {1: 750, 2: 750, 3: 1750}[stage]   # 30 s / 30 s / 70 s
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, (8,), np.float32)
        self._renderer = None
        self.s = np.zeros(7)
        self.phase = 0
        self.ceiling = 900.0

    # ---------------------------------------------------------------- helpers
    def _obs(self):
        x, y, vx, vy, th, om, fuel = self.s
        ss = lambda v, k: math.copysign(math.sqrt(abs(v) / k), v)  # signed sqrt: zoom near 0
        o = [ss(x, 100), ss(y, 400), ss(vx, 50), ss(vy, 50), th / 0.5, om / 1.0,
             fuel / self.p.fuel_max, float(self.phase)]
        return np.clip(np.array(o, dtype=np.float32), -5, 5)

    def _potential(self, s, phase):
        """Potential-based shaping: reward = GAMMA*phi(s') - phi(s). Cannot be farmed."""
        x, y, vx, vy, th, om, _ = s
        p = self.p
        if phase == 0:   # ascent: steer the *predicted apogee* onto the target
            pred = y + vy * abs(vy) / (2 * p.g) if vy > 0 else y
            return -(10 * abs(pred - p.target_alt) / p.target_alt
                     + 4 * abs(x) / 50 + 4 * abs(th) + 1.5 * abs(vx) / 20 + abs(om))
        # descent: follow a gentle brake-profile v_ref(y) (8 m/s^2 < available decel)
        v_ref = -(1.0 + math.sqrt(16.0 * max(y, 0.0)))
        return -(6 * abs(x) / 100 + 6 * abs(vy - v_ref) / 60
                 + 3 * abs(vx) / 20 + 3 * abs(th) + abs(om))

    # -------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r, p, xr = self.np_random, self.p, self.x_range
        landing = self.stage == 1 or (self.stage == 3 and r.random() < self.p_landing)
        if landing:      # high above the pad, falling, off-centre
            self.s = np.array([r.uniform(-xr, xr), 400 + r.uniform(-50, 50),
                               r.uniform(-xr / 10, xr / 10), r.uniform(-40, -5),
                               r.uniform(-0.15, 0.15), r.uniform(-0.1, 0.1),
                               r.uniform(200, 400)])
            self.phase, self.airborne = 1, True
            self.ceiling = self.s[1] + 30.0      # climbing above this = out of bounds
        else:            # on the pad, full tank
            self.s = np.array([0, 0, 0, 0, 0, 0, p.fuel_max], dtype=np.float64)
            self.phase, self.airborne = 0, False
            self.ceiling = 900.0
            if self.air_start_prob > 0 and r.random() < self.air_start_prob:
                self.s = np.array([r.uniform(-3, 3), r.uniform(1.5, 150), r.uniform(-2, 2),
                                   r.uniform(0, 60), r.uniform(-0.05, 0.05), r.uniform(-0.03, 0.03),
                                   p.fuel_max - r.uniform(0, 60)])
                self.airborne = True
        self._assist = (self.phase == 0 and not self.airborne and self.launch_assist_alt > 0)
        self.y_max = float(self.s[1])
        self._hw = min(self.y_max, p.target_alt) if self.phase == 0 else 0.0
        self.steps = 0
        self.contact = False
        self.throttle = 0.0
        self.gimbal = 0.0
        if self.wind_override is not None:
            self.wind_base = float(self.wind_override)
        elif self.wind_enabled:
            self.wind_base = float(r.uniform(-p.wind_max, p.wind_max))
        else:
            self.wind_base = 0.0
        self.gust = 0.0
        self.wind = 0.0
        self.message = ""
        self._phi = self._potential(self.s, self.phase)
        if self._renderer:
            self._renderer.reset()
        return self._obs(), {}

    def step(self, action):
        p = self.p
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        raw_thr = float((a[0] + 1) / 2)
        if p.min_throttle > 0:
            thr_cmd = 0.0 if raw_thr < 0.5 * p.min_throttle else max(p.min_throttle, raw_thr)
        else:
            thr_cmd = raw_thr
        gim_cmd = float(a[1]) * p.gimbal_max
        if self._assist:                      # launch sequencer owns the controls until tower clear
            thr_cmd, gim_cmd = 1.0, 0.0
        if self.engine_failed:
            thr_cmd = 0.0
        if self.gimbal_failed:
            gim_cmd = self.gimbal
        phase0, phi_prev = self.phase, self._phi
        self.contact = False
        if self.wind_enabled or self.wind_override is not None:
            if self.wind_override is not None:
                self.wind_base = float(self.wind_override)
            if p.gust_amp > 0:
                self.gust = 0.94 * self.gust + float(self.np_random.normal(0.0, 0.25 * p.gust_amp))
            else:
                self.gust = 0.0
            shear = 0.2 + 0.8 * min(max(self.s[1], 0.0) / 150.0, 1.0)
            self.wind = (self.wind_base + self.gust) * shear
        else:
            self.wind = 0.0

        max_dg = p.gimbal_rate * p.dt if p.gimbal_rate > 0 else float("inf")
        for _ in range(p.action_repeat):
            if p.tau_thr > 0:
                self.throttle += (thr_cmd - self.throttle) * min(1.0, p.dt / p.tau_thr)
            else:
                self.throttle = thr_cmd
            if not self.gimbal_failed:
                dg = max(-max_dg, min(max_dg, gim_cmd - self.gimbal))
                self.gimbal += dg
            self.s = physics_step(
                self.s, self.throttle, self.gimbal, p,
                wind_x=self.wind, thrust_scale=self.thrust_scale, rcs_enabled=(not self.rcs_failed),
            )
            y = self.s[1]
            if y > 1.0:
                self.airborne = True
            if self.airborne:
                self.y_max = max(self.y_max, y)
                if y <= 0.0:
                    self.contact = True
                    break
            elif y <= 0.0:   # resting on the pad before lift-off
                self.s[[0, 1, 2, 4, 5]] = 0.0
                self.s[3] = max(self.s[3], 0.0)

        if self._assist and self.s[1] >= self.launch_assist_alt:
            self._assist = False              # hand over to the neural network
        x, y, vx, vy, th, om, fuel = self.s
        self.steps += 1
        terminated = success = False
        info = {}

        reward = self._potential(self.s, phase0) - phi_prev   # shaping
        reward -= 0.04 + 0.05 * self.throttle                          # time + fuel cost
        if phase0 == 0:                                                # altitude credit that survives a crash
            hw = min(self.y_max, p.target_alt)
            reward += 40 * (hw - self._hw) / p.target_alt
            self._hw = hw

        # ---- apogee reached: switch phase, score the ascent
        if self.phase == 0 and not self.contact and vy <= 0 and self.y_max > 0.5 * p.target_alt:
            err = abs(self.y_max - p.target_alt) / p.target_alt
            reward += 15 * max(0.0, 1 - 2 * err) + 15 * min(fuel / p.fuel_reserve, 1.0)
            self.phase = 1
            self.ceiling = y + 30.0
            info["apogee"] = self.y_max
            if self.stage == 2:
                terminated = success = True
                self.message = "APOGEE"

        # ---- touchdown / failure
        if self.contact:
            terminated = True
            speed = math.hypot(vx, vy)
            ok = (self.phase == 1 and abs(x) < 5 and abs(vy) < 3 and abs(vx) < 2
                  and abs(th) < 0.1 and abs(om) < 0.5)
            # wide, smooth landing-quality basin: near-misses beat hard crashes
            d2 = (vy / 6) ** 2 + (vx / 4) ** 2 + (x / 15) ** 2 + (th / 0.3) ** 2 + om ** 2
            q = 1.0 / (1.0 + d2) if self.phase == 1 else 0.0
            if self.phase == 1:
                reward += 80 * q - 20 - min(speed, 60)
            else:
                reward -= 30
            if ok:
                reward += 80
                success = True
                self.message = "LANDED"
            else:
                self.message = "CRASHED"
            info["landing_speed"] = speed
        elif (not self.free_flight) and (abs(x) > 400 or y > self.ceiling or abs(th) > math.pi / 2):
            terminated = True
            reward -= 60
            self.message = "OUT OF BOUNDS"

        if (not self.free_flight) and (not terminated) and (not self.airborne) and self.stage != 1 and self.steps >= 50:
            terminated = True
            reward -= 100
            self.message = "NO LIFTOFF"
        self._phi = self._potential(self.s, self.phase)
        truncated = (not self.free_flight) and (not terminated) and self.steps >= self.max_steps
        if truncated:
            reward -= 60          # stalling must never beat attempting the landing
            self.message = "TIMEOUT"
        info.update(is_success=success, phase=self.phase, fuel=fuel, altitude=y, wind=self.wind)
        return self._obs(), float(reward * REWARD_SCALE), terminated, truncated, info

    def reset_settings(self):
        """Restore live simulation settings to their defaults."""
        self.p.g = self._default_g
        self.p.gust_amp = self._default_gust_amp
        self.wind_override = None
        self.thrust_scale = 1.0
        self.engine_failed = False
        self.rcs_failed = False
        self.gimbal_failed = False

    def render(self):
        if self.render_mode != "human":
            return
        if self._renderer is None:
            from render import Renderer
            self._renderer = Renderer(self.p, self.metadata["render_fps"])
        t = self.steps * self.p.dt * self.p.action_repeat
        self._renderer.draw(self.s, self.phase, self.throttle, self.gimbal, t, self.message, wind=self.wind, env=self)

    def close(self):
        if self._renderer:
            import pygame
            pygame.quit()
            self._renderer = None
