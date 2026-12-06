"""Pygame renderer with live HUD. Rocket is drawn 3x size for visibility."""
import math
import random

import pygame

W, H = 1000, 800


class Renderer:
    def __init__(self, params, fps=25):
        pygame.init()
        pygame.display.set_caption("RTLS Rocket Simulator")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas,menlo,dejavusansmono", 16)
        self.small = pygame.font.SysFont("consolas,menlo,dejavusansmono", 13)
        self.big = pygame.font.SysFont("consolas,menlo,dejavusansmono", 40, bold=True)
        self.p, self.fps = params, fps
        self.ground, self.cx, self.vis = H - 70, W // 2, 3.0
        self.scale = 1.4
        self.trail = []
        self.particles = []
        rng = random.Random(42)
        self._stars = [(rng.randint(0, W), rng.randint(0, int(H * 0.72)), rng.uniform(0.5, 2.0), rng.uniform(0, 6.28))
                       for _ in range(70)]
        self._clouds = [[rng.uniform(0, W), rng.uniform(80, H * 0.56), rng.randint(60, 130), rng.uniform(0.5, 1.0)]
                        for _ in range(10)]
        self.settings_open = False
        self.paused = False
        self._drag = None
        self._btn_settings = pygame.Rect(W - 142, 12, 128, 30)
        self._btn_pause = pygame.Rect(W - 254, 12, 102, 30)

    def reset(self):
        self.trail = []
        self.particles = []

    def _s(self, x, y):
        return (self.cx + x * self.scale, self.ground - y * self.scale)

    @staticmethod
    def _b2w(ox, oy, th, bx, by):          # body frame -> world frame
        s, c = math.sin(th), math.cos(th)
        return ox + bx * c + by * s, oy - bx * s + by * c

    def _btn(self, scr, rect, label, active=False, accent=(65, 130, 220), text_col=(235, 240, 250)):
        bg = accent if active else (36, 44, 68)
        border = (140, 185, 255) if active else (80, 92, 126)
        pygame.draw.rect(scr, bg, rect, border_radius=5)
        pygame.draw.rect(scr, border, rect, 1, border_radius=5)
        img = self.small.render(label, True, text_col)
        scr.blit(img, (rect.centerx - img.get_width() // 2, rect.centery - img.get_height() // 2))

    @staticmethod
    def _slider_val(x, rect, vmin, vmax):
        frac = max(0.0, min(1.0, (x - rect.x) / max(1, rect.w)))
        return vmin + frac * (vmax - vmin)

    def _draw_slider(self, scr, rect, val, vmin, vmax, col=(90, 175, 255)):
        pygame.draw.rect(scr, (48, 56, 82), rect, border_radius=4)
        frac = max(0.0, min(1.0, (val - vmin) / max(1e-9, vmax - vmin)))
        fill = pygame.Rect(rect.x, rect.y, int(rect.w * frac), rect.h)
        pygame.draw.rect(scr, col, fill, border_radius=4)
        kx = rect.x + int(rect.w * frac)
        pygame.draw.circle(scr, (235, 242, 255), (kx, rect.centery), 7)

    def _panel_layout(self):
        return {
            "panel": pygame.Rect(14, 264, 340, 456),
            "close": pygame.Rect(322, 272, 22, 20),
            "wind_auto": pygame.Rect(284, 300, 56, 18),
            "wind_sl": pygame.Rect(28, 325, 232, 8),
            "wind_m": pygame.Rect(270, 319, 32, 20),
            "wind_p": pygame.Rect(308, 319, 32, 20),
            "gust_sl": pygame.Rect(28, 369, 232, 8),
            "gust_m": pygame.Rect(270, 363, 32, 20),
            "gust_p": pygame.Rect(308, 363, 32, 20),
            "fuel_0": pygame.Rect(212, 388, 34, 18),
            "fuel_low": pygame.Rect(250, 388, 42, 18),
            "fuel_full": pygame.Rect(296, 388, 44, 18),
            "fuel_sl": pygame.Rect(28, 413, 312, 8),
            "thr_sl": pygame.Rect(28, 457, 312, 8),
            "g_moon": pygame.Rect(186, 476, 48, 18),
            "g_mars": pygame.Rect(238, 476, 46, 18),
            "g_earth": pygame.Rect(288, 476, 52, 18),
            "g_sl": pygame.Rect(28, 501, 312, 8),
            "eng_fail": pygame.Rect(28, 548, 312, 26),
            "rcs_fail": pygame.Rect(28, 580, 312, 26),
            "gim_fail": pygame.Rect(28, 612, 312, 26),
            "pause": pygame.Rect(28, 654, 150, 30),
            "reset": pygame.Rect(190, 654, 150, 30),
        }

    def _apply_drag(self, mx, env, ui):
        if self._drag == "wind":
            v = round(self._slider_val(mx, ui["wind_sl"], -25.0, 25.0), 1)
            env.wind_override = v
            env.wind_base = v
        elif self._drag == "gust":
            env.p.gust_amp = round(self._slider_val(mx, ui["gust_sl"], 0.0, 15.0), 1)
            if env.p.gust_amp == 0.0:
                env.gust = 0.0
        elif self._drag == "fuel":
            env.s[6] = round(self._slider_val(mx, ui["fuel_sl"], 0.0, env.p.fuel_max), 1)
        elif self._drag == "thr":
            env.thrust_scale = round(self._slider_val(mx, ui["thr_sl"], 0.0, 1.0), 2)
        elif self._drag == "g":
            env.p.g = round(self._slider_val(mx, ui["g_sl"], 1.6, 20.0), 2)

    def _handle_events(self, env):
        ui = self._panel_layout()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_TAB:
                    self.settings_open = not self.settings_open
                elif e.key == pygame.K_p:
                    self.paused = not self.paused
                elif e.key == pygame.K_ESCAPE and self.settings_open:
                    self.settings_open = False
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                self._drag = None
            elif e.type == pygame.MOUSEMOTION and self._drag and env is not None:
                self._apply_drag(e.pos[0], env, ui)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                pos = e.pos
                if self._btn_settings.collidepoint(pos):
                    self.settings_open = not self.settings_open
                    continue
                if self._btn_pause.collidepoint(pos):
                    self.paused = not self.paused
                    continue
                if not self.settings_open or env is None:
                    continue
                if ui["close"].collidepoint(pos):
                    self.settings_open = False
                elif ui["wind_auto"].collidepoint(pos):
                    env.wind_override = None
                elif ui["wind_m"].collidepoint(pos):
                    env.wind_base = max(-25.0, round(env.wind_base - 2.0, 1))
                    env.wind_override = env.wind_base
                elif ui["wind_p"].collidepoint(pos):
                    env.wind_base = min(25.0, round(env.wind_base + 2.0, 1))
                    env.wind_override = env.wind_base
                elif ui["gust_m"].collidepoint(pos):
                    env.p.gust_amp = max(0.0, round(env.p.gust_amp - 1.0, 1))
                    if env.p.gust_amp == 0.0:
                        env.gust = 0.0
                elif ui["gust_p"].collidepoint(pos):
                    env.p.gust_amp = min(15.0, round(env.p.gust_amp + 1.0, 1))
                elif ui["fuel_0"].collidepoint(pos):
                    env.s[6] = 0.0
                elif ui["fuel_low"].collidepoint(pos):
                    env.s[6] = 60.0
                elif ui["fuel_full"].collidepoint(pos):
                    env.s[6] = env.p.fuel_max
                elif ui["g_moon"].collidepoint(pos):
                    env.p.g = 1.62
                elif ui["g_mars"].collidepoint(pos):
                    env.p.g = 3.72
                elif ui["g_earth"].collidepoint(pos):
                    env.p.g = 9.81
                elif ui["eng_fail"].collidepoint(pos):
                    env.engine_failed = not env.engine_failed
                elif ui["rcs_fail"].collidepoint(pos):
                    env.rcs_failed = not env.rcs_failed
                elif ui["gim_fail"].collidepoint(pos):
                    env.gimbal_failed = not env.gimbal_failed
                elif ui["pause"].collidepoint(pos):
                    self.paused = not self.paused
                elif ui["reset"].collidepoint(pos):
                    env.reset_settings()
                elif ui["wind_sl"].inflate(0, 14).collidepoint(pos):
                    self._drag = "wind"; self._apply_drag(pos[0], env, ui)
                elif ui["gust_sl"].inflate(0, 14).collidepoint(pos):
                    self._drag = "gust"; self._apply_drag(pos[0], env, ui)
                elif ui["fuel_sl"].inflate(0, 14).collidepoint(pos):
                    self._drag = "fuel"; self._apply_drag(pos[0], env, ui)
                elif ui["thr_sl"].inflate(0, 14).collidepoint(pos):
                    self._drag = "thr"; self._apply_drag(pos[0], env, ui)
                elif ui["g_sl"].inflate(0, 14).collidepoint(pos):
                    self._drag = "g"; self._apply_drag(pos[0], env, ui)

    def _draw_settings_panel(self, scr, env):
        ui = self._panel_layout()
        p = ui["panel"]
        surf = pygame.Surface((p.w, p.h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (16, 22, 38, 232), (0, 0, p.w, p.h), border_radius=8)
        pygame.draw.rect(surf, (85, 110, 160, 240), (0, 0, p.w, p.h), 1, border_radius=8)
        scr.blit(surf, p.topleft)

        scr.blit(self.font.render("SIMULATION SETTINGS", True, (220, 232, 255)), (28, 272))
        self._btn(scr, ui["close"], "X", active=True, accent=(90, 45, 55))

        mode = "MANUAL" if env.wind_override is not None else "AUTO"
        scr.blit(self.small.render(f"Wind Base: {env.wind_base:+5.1f} m/s ({mode})", True, (205, 215, 235)), (28, 301))
        self._btn(scr, ui["wind_auto"], "Auto", active=(env.wind_override is None))
        self._draw_slider(scr, ui["wind_sl"], env.wind_base, -25.0, 25.0, (110, 190, 255))
        self._btn(scr, ui["wind_m"], "-2"); self._btn(scr, ui["wind_p"], "+2")

        scr.blit(self.small.render(f"Gust Amp:  {env.p.gust_amp:5.1f} m/s", True, (205, 215, 235)), (28, 345))
        self._draw_slider(scr, ui["gust_sl"], env.p.gust_amp, 0.0, 15.0, (130, 175, 255))
        self._btn(scr, ui["gust_m"], "-1"); self._btn(scr, ui["gust_p"], "+1")

        scr.blit(self.small.render(f"Fuel:      {env.s[6]:5.0f} / {env.p.fuel_max:.0f} kg", True, (205, 215, 235)), (28, 389))
        self._btn(scr, ui["fuel_0"], "0", accent=(160, 55, 55), active=(env.s[6] <= 0.1))
        self._btn(scr, ui["fuel_low"], "Low", accent=(170, 120, 40), active=(0.1 < env.s[6] <= 80.0))
        self._btn(scr, ui["fuel_full"], "Full", accent=(50, 140, 85), active=(env.s[6] >= env.p.fuel_max - 1.0))
        self._draw_slider(scr, ui["fuel_sl"], env.s[6], 0.0, env.p.fuel_max, (80, 200, 120))

        scr.blit(self.small.render(f"Max Thrust: {int(round(env.thrust_scale * 100)):3d}%", True, (205, 215, 235)), (28, 433))
        self._draw_slider(scr, ui["thr_sl"], env.thrust_scale, 0.0, 1.0, (255, 150, 50))

        scr.blit(self.small.render(f"Gravity:   {env.p.g:5.2f} m/s2", True, (205, 215, 235)), (28, 477))
        self._btn(scr, ui["g_moon"], "Moon", active=abs(env.p.g - 1.62) < 0.05)
        self._btn(scr, ui["g_mars"], "Mars", active=abs(env.p.g - 3.72) < 0.05)
        self._btn(scr, ui["g_earth"], "Earth", active=abs(env.p.g - 9.81) < 0.05)
        self._draw_slider(scr, ui["g_sl"], env.p.g, 1.6, 20.0, (190, 145, 255))

        scr.blit(self.small.render("THRUSTER / ACTUATOR BREAKDOWNS", True, (240, 175, 140)), (28, 526))
        self._btn(scr, ui["eng_fail"], f"Main Engine Breakdown: {'ACTIVE' if env.engine_failed else 'OK'}",
                  active=env.engine_failed, accent=(185, 50, 50))
        self._btn(scr, ui["rcs_fail"], f"RCS Thruster Breakdown: {'ACTIVE' if env.rcs_failed else 'OK'}",
                  active=env.rcs_failed, accent=(185, 50, 50))
        self._btn(scr, ui["gim_fail"], f"Gimbal Actuator Jam:   {'ACTIVE' if env.gimbal_failed else 'OK'}",
                  active=env.gimbal_failed, accent=(185, 50, 50))

        self._btn(scr, ui["pause"], "Resume (P)" if self.paused else "Pause (P)",
                  active=self.paused, accent=(175, 120, 35))
        self._btn(scr, ui["reset"], "Reset Defaults")
        scr.blit(self.small.render("Live sliders apply immediately | Tab: toggle", True, (145, 158, 185)), (28, 694))

    def draw(self, s, phase, throttle, gimbal, t, message="", wind=0.0, env=None):
        while True:
            self._handle_events(env)
            self._render_frame(s, phase, throttle, gimbal, t, message, wind, env)
            self.clock.tick(self.fps)
            if not self.paused or env is None:
                break

    def _draw_sky_and_clouds(self, scr, y, t, wind):
        # Gradient sky darkening slightly with altitude
        alt_k = min(max(y, 0.0) / 800.0, 1.0)
        top = (int(8 * (1 - 0.5 * alt_k)), int(14 * (1 - 0.5 * alt_k)), int(34 * (1 - 0.4 * alt_k)))
        bot = (int(26 * (1 - 0.4 * alt_k)), int(44 * (1 - 0.4 * alt_k)), int(78 * (1 - 0.35 * alt_k)))
        bands = 24
        bh = (self.ground + bands - 1) // bands
        for i in range(bands):
            u = i / max(1, bands - 1)
            col = tuple(int(top[c] + (bot[c] - top[c]) * u) for c in range(3))
            pygame.draw.rect(scr, col, (0, i * bh, W, min(bh, self.ground - i * bh)))

        # Twinkling stars in upper sky
        for sx, sy, sr, ph in self._stars:
            fade = max(0.0, 1.0 - sy / (H * 0.65))
            tw = 0.55 + 0.45 * math.sin(t * 1.8 + ph)
            b = int(190 * fade * tw)
            if b > 20:
                pygame.draw.circle(scr, (b, b + 15, min(255, b + 40)), (sx, sy), max(1, int(sr)))

        # Drifting wind clouds (move with live wind!)
        for c in self._clouds:
            if not self.paused:
                c[0] = (c[0] + wind * 0.22 * c[3]) % (W + 200)
            cx = c[0] - 100
            cy, cw = int(c[1]), c[2]
            surf = pygame.Surface((cw, 36), pygame.SRCALPHA)
            alpha = int(28 + 16 * c[3])
            pygame.draw.ellipse(surf, (180, 200, 230, alpha), (0, 10, cw, 24))
            pygame.draw.ellipse(surf, (195, 215, 240, alpha), (int(cw * 0.18), 2, int(cw * 0.55), 24))
            pygame.draw.ellipse(surf, (175, 195, 225, alpha), (int(cw * 0.42), 6, int(cw * 0.45), 22))
            scr.blit(surf, (int(cx), cy))

    def _draw_terrain_and_pad(self, scr, p, t):
        # Distant ridge silhouette
        ridge = [(0, self.ground), (0, self.ground - 22), (160, self.ground - 40),
                 (330, self.ground - 18), (540, self.ground - 46), (760, self.ground - 24),
                 (920, self.ground - 36), (W, self.ground - 20), (W, self.ground)]
        pygame.draw.polygon(scr, (18, 28, 44), ridge)

        # Ground & concrete apron
        pygame.draw.rect(scr, (28, 42, 36), (0, self.ground, W, H - self.ground))
        pygame.draw.line(scr, (60, 88, 72), (0, self.ground), (W, self.ground), 2)
        apron_l, apron_r = self._s(-16, 0)[0], self._s(16, 0)[0]
        pygame.draw.rect(scr, (55, 62, 72), (apron_l, self.ground, apron_r - apron_l, 12))

        # Launch tower / strongback lattice left of pad
        tx0, tx1 = self._s(-11.5, 0)[0], self._s(-8.5, 0)[0]
        ty_top = self._s(0, 32.0)[1]
        if tx1 - tx0 >= 3 and self.ground - ty_top >= 8:
            pygame.draw.line(scr, (95, 108, 128), (tx0, self.ground), (tx0, ty_top), 2)
            pygame.draw.line(scr, (95, 108, 128), (tx1, self.ground), (tx1, ty_top), 2)
            steps = 6
            for k in range(steps):
                y0 = self.ground - (self.ground - ty_top) * k / steps
                y1 = self.ground - (self.ground - ty_top) * (k + 1) / steps
                pygame.draw.line(scr, (75, 86, 105), (tx0, y0), (tx1, y1), 1)
                pygame.draw.line(scr, (75, 86, 105), (tx1, y0), (tx0, y1), 1)
            arm_x = self._s(-3.5, 0)[0]
            pygame.draw.line(scr, (125, 138, 158), (tx1, ty_top + 6), (arm_x, ty_top + 6), 2)

        # Landing pad + edge beacons
        l, r = self._s(-5, 0)[0], self._s(5, 0)[0]
        pygame.draw.rect(scr, (220, 190, 65), (l, self.ground - 3, r - l, 6))
        blink = (int(t * 2.5) % 2) == 0
        bcol = (255, 180, 50) if blink else (130, 85, 25)
        pygame.draw.circle(scr, bcol, (int(l), self.ground - 3), 3)
        pygame.draw.circle(scr, bcol, (int(r), self.ground - 3), 3)

        # Target apogee line
        ty = self._s(0, p.target_alt)[1]
        for xx in range(0, W, 24):
            pygame.draw.line(scr, (90, 90, 140), (xx, ty), (xx + 12, ty))
        scr.blit(self.font.render("target apogee", True, (110, 110, 170)), (8, ty - 18))

    def _update_and_draw_particles(self, scr, ox, oy, th, gimbal, throttle, fuel, y, wind):
        if not self.paused and throttle > 0.04 and fuel > 0:
            n = self._b2w(ox, oy, th, 0, -5 * self.vis)
            ang = th + gimbal
            ex, ey = -math.sin(ang), -math.cos(ang)
            if y < 32.0:  # ground blast dust/steam
                for _ in range(3):
                    side = random.choice((-1.0, 1.0))
                    self.particles.append([
                        n[0] + random.uniform(-2, 2), max(1.0, n[1] * 0.3),
                        side * random.uniform(8, 28) * throttle + wind * 0.4,
                        random.uniform(2, 9) * throttle,
                        random.uniform(5, 10), 1.0, (205, 198, 185),
                    ])
            else:         # exhaust smoke puff
                self.particles.append([
                    n[0] + ex * 4, n[1] + ey * 4,
                    ex * 16 * throttle + wind * 0.6 + random.uniform(-2, 2),
                    ey * 16 * throttle + random.uniform(-2, 2),
                    random.uniform(3, 6), 0.85, (170, 178, 190),
                ])
        del self.particles[:-140]

        alive = []
        for pt in self.particles:
            if not self.paused:
                pt[0] += pt[2] * 0.04
                pt[1] = max(0.5, pt[1] + pt[3] * 0.04)
                pt[2] += (wind * 0.5 - pt[2]) * 0.04
                pt[4] += 0.25
                pt[5] -= 0.032
            if pt[5] > 0.04:
                alive.append(pt)
                sx, sy = self._s(pt[0], pt[1])
                rad = max(2, int(pt[4] * self.scale))
                if -rad < sx < W + rad and -rad < sy < H + rad:
                    ps = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                    a = int(120 * pt[5])
                    pygame.draw.circle(ps, (*pt[6], a), (rad, rad), rad)
                    scr.blit(ps, (int(sx - rad), int(sy - rad)))
        self.particles = alive

    def _render_frame(self, s, phase, throttle, gimbal, t, message="", wind=0.0, env=None):
        x, y, vx, vy, th, om, fuel = s
        if env is not None and self.paused:
            shear = 0.2 + 0.8 * min(max(y, 0.0) / 150.0, 1.0)
            wind = (env.wind_base + env.gust) * shear
        p, v, scr = self.p, self.vis, self.screen
        self.scale = min(1.4, (self.ground - 70) / max(450.0, y + 60.0))

        self._draw_sky_and_clouds(scr, y, t, wind)
        self._draw_terrain_and_pad(scr, p, t)

        if not self.paused or not self.trail:
            self.trail.append((x, y))
        del self.trail[:-2000]
        if len(self.trail) > 1:
            pygame.draw.lines(scr, (110, 195, 255), False,
                              [self._s(a, b) for a, b in self.trail], 2)

        ox, oy = x, y + 5.2 * v
        P = lambda bx, by: self._s(*self._b2w(ox, oy, th, bx * v, by * v))
        self._update_and_draw_particles(scr, ox, oy, th, gimbal, throttle, fuel, y, wind)

        if throttle > 0.02 and fuel > 0:                                         # plume + shock core
            n = self._b2w(ox, oy, th, 0, -5 * v)
            ang = th + gimbal
            ex, ey = -math.sin(ang), -math.cos(ang)
            L = 24 * throttle * (0.85 + 0.3 * random.random())
            for k, col in ((1.0, (255, 115, 25)), (0.7, (255, 185, 55)), (0.4, (255, 245, 185))):
                tip = (n[0] + ex * L * k, n[1] + ey * L * k)
                w = 2.2 * k
                a_ = (n[0] - ey * w, n[1] + ex * w)
                b_ = (n[0] + ey * w, n[1] - ex * w)
                pygame.draw.polygon(scr, col, [self._s(*a_), self._s(*tip), self._s(*b_)])
        elif abs(gimbal) > 0.02 and (env is None or not env.rcs_failed):         # cold-gas RCS puff at nose
            side = -1.0 if gimbal > 0 else 1.0
            n = self._b2w(ox, oy, th, 0.6 * v * side, 2.8 * v)
            rx, ry = math.cos(th) * side, -math.sin(th) * side
            px, py = -math.sin(th), -math.cos(th)
            L = 10 * min(abs(gimbal) / p.gimbal_max, 1.0) * (0.85 + 0.3 * random.random())
            tip = (n[0] + rx * L, n[1] + ry * L)
            pygame.draw.polygon(scr, (200, 230, 255),
                                [self._s(n[0] - px * 1.2, n[1] - py * 1.2),
                                 self._s(*tip),
                                 self._s(n[0] + px * 1.2, n[1] + py * 1.2)])

        # Braced landing legs + engine nozzle bell + shaded booster body + grid fins
        for sx in (-1, 1):
            pygame.draw.line(scr, (175, 182, 195), P(0.6 * sx, -3.3), P(2.2 * sx, -5.2), 2)
            pygame.draw.line(scr, (125, 132, 145), P(0.6 * sx, -4.4), P(1.6 * sx, -4.6), 1)
            pygame.draw.line(scr, (90, 98, 115), P(0.6 * sx, 2.3), P(1.25 * sx, 2.5), 2)  # grid fin
        pygame.draw.polygon(scr, (70, 74, 84), [P(-0.32, -5.0), P(0.32, -5.0), P(0.45, -5.5), P(-0.45, -5.5)])
        pygame.draw.polygon(scr, (228, 232, 240), [P(-0.6, -5), P(0.6, -5), P(0.6, 3), P(0, 5.5), P(-0.6, 3)])
        pygame.draw.polygon(scr, (185, 192, 206), [P(0.0, -5), P(0.6, -5), P(0.6, 3), P(0, 5.5)])  # shading
        pygame.draw.polygon(scr, (42, 48, 62), [P(-0.6, 2.1), P(0.6, 2.1), P(0.6, 2.9), P(-0.6, 2.9)])  # interstage
        pygame.draw.polygon(scr, (205, 58, 58), [P(-0.6, 3), P(0, 5.5), P(0.6, 3)])

        lines = [f"T+ {t:6.1f} s",
                 "PHASE  ASCENT" if phase == 0 else "PHASE  DESCENT / LANDING",
                 f"ALT    {y:7.1f} m", f"Vy     {vy:7.1f} m/s", f"Vx     {vx:7.1f} m/s",
                 f"X      {x:7.1f} m", f"TILT   {math.degrees(th):7.1f} deg",
                 f"RATE   {math.degrees(om):7.1f} deg/s", f"GIMBAL {math.degrees(gimbal):7.1f} deg",
                 f"FUEL   {fuel:7.1f} kg",
                 f"WIND   {wind:+7.1f} m/s {'->' if wind >= 0 else '<-'}"]
        for i, ln in enumerate(lines):
            scr.blit(self.font.render(ln, True, (220, 230, 240)), (14, 12 + 20 * i))

        for gx, val, col, name in ((W - 70, throttle, (255, 150, 40), "THR"),
                                   (W - 130, fuel / p.fuel_max, (80, 200, 120), "FUEL")):
            pygame.draw.rect(scr, (60, 60, 80), (gx, 60, 30, 200), 2)
            pygame.draw.rect(scr, col, (gx + 2, 60 + 198 - int(196 * val), 26, int(196 * val)))
            scr.blit(self.font.render(name, True, (200, 200, 210)), (gx - 2, 265))

        self._btn(scr, self._btn_pause, "RESUME" if self.paused else "PAUSE",
                  active=self.paused, accent=(175, 120, 35))
        self._btn(scr, self._btn_settings, "SETTINGS", active=self.settings_open)

        if env is not None:
            faults = []
            if env.engine_failed:
                faults.append("ENGINE BREAKDOWN")
            elif env.thrust_scale < 0.99:
                faults.append(f"LOW THRUST {int(round(env.thrust_scale * 100))}%")
            if env.rcs_failed:
                faults.append("RCS BREAKDOWN")
            if env.gimbal_failed:
                faults.append("GIMBAL JAM")
            if env.s[6] <= 80.0:
                faults.append("LOW FUEL" if env.s[6] > 0.0 else "FUEL EMPTY")
            for idx, txt in enumerate(faults):
                scr.blit(self.font.render(f"! {txt}", True, (255, 105, 95)), (W - 254, 295 + 22 * idx))
            if self.settings_open:
                self._draw_settings_panel(scr, env)

        if message:
            img = self.big.render(message, True, (255, 255, 255))
            scr.blit(img, (W // 2 - img.get_width() // 2, 300))
        elif self.paused:
            img = self.big.render("PAUSED", True, (255, 215, 110))
            scr.blit(img, (W // 2 - img.get_width() // 2, 40))
        pygame.display.flip()
