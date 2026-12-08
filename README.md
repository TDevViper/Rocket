# 🚀 RTLS Rocket

**An autonomous rocket that launches, reaches apogee, and lands itself back on the pad — controlled by a neural network trained with Deep Reinforcement Learning.**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Gymnasium](https://img.shields.io/badge/env-Gymnasium-green)
![PPO](https://img.shields.io/badge/RL-PPO%20(Stable--Baselines3)-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP%20128×128-red)
![Pygame](https://img.shields.io/badge/render-Pygame-yellow)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A physics-based 2D rocket simulator where a **Multi-Layer Perceptron** policy maps raw telemetry directly to **throttle** and **thrust-vector (gimbal)** commands. The agent flies a full **Return-To-Launch-Site (RTLS)** mission: vertical ascent → apogee → propulsive "suicide burn" → soft touchdown on the exact same pad — through wind, gusts, weak engines, and thruster failures.

---

## ✨ Highlights

- **Realistic 2D rigid-body physics** — variable mass, thrust-vector control, throttle lag, gimbal slew limits, minimum throttle, atmospheric drag, centre-of-pressure aero torque, cold-gas RCS.
- **Weather & faults built in** — steady wind, gusts, wind shear, engine cutout, RCS failure, gimbal jam, reduced thrust, Moon/Mars gravity.
- **Standard Gymnasium interface** — plug in any RL algorithm.
- **Curriculum training** — landing first, then ascent, then the full end-to-end mission.
- **Interactive Pygame viewer** — thrust plumes, particles, trajectory trail, live HUD, and a **live settings panel** to inject wind and failures while the rocket flies.
- **Fly it yourself** — keyboard mode to feel the thrust-to-weight ratio and gimbal response before training.

---

## 📸 Screenshots

### Live Simulation & HUD
![Simulator](screenshots/simulator.png)

### Live Settings Panel (wind, gusts, thrust, gravity, failures)
![Settings](screenshots/settings.png)

### Autonomous Landing
![Landing](screenshots/landing.png)

---

## 🛰 Mission Profile

```text
                      ◄── APOGEE  (target 400 m)
                     ·  ·
                  ·        ·          phase 0 → 1 switches at apogee
      ASCENT   ·              ·   DESCENT & LANDING
   (phase 0)  ·                 ·    (phase 1)
             ·                    ·
             ·                     ·  ◄── suicide burn
             ·                      ·
         ┌───┴───┐                  ▼
 ════════╧ PAD ═══╧═════════════════ ■ touchdown on the same pad
```

---

## 🏗 System Architecture

```text
   Telemetry (8 values)                 ┌─────────────────────────────┐
 x · y · vx · vy · θ · ω · fuel · phase │  PPO policy                 │
 ─────────────────────────────────────► │  MLP [128, 128]             │
                                        │  → throttle, gimbal         │
                                        └──────────────┬──────────────┘
                                                       │ actions (25 Hz)
                                                       ▼
        wind · gusts · faults ───────►  ┌─────────────────────────────┐
                                        │ RocketEnv  (Gymnasium)      │
                                        │ 2D rigid-body physics       │
                                        └──────────────┬──────────────┘
                                                       │ state
                                                       ▼
                                        Pygame renderer · HUD · live settings
```

---

## 🚀 Quick Start

Requirements: Python 3.9+ (no GPU needed — training runs on CPU).

```bash
git clone <your-repo-url> RTLS-Rocket
cd RTLS-Rocket
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**1. Fly it yourself** (keyboard)
```bash
python manual.py
```

**2. Watch the trained agent fly the full mission**
```bash
python evaluate.py --model models/stage3_final.zip --stage 3
```

**3. Train your own** (landing → ascent → full mission)
```bash
./run_all.sh
tensorboard --logdir runs        # open http://localhost:6006
```

---

## 🎮 Controls

### Manual flight (`manual.py`)

| Key | Action |
| --- | --- |
| `W` / `↑` | Throttle up |
| `S` / `↓` | Throttle down |
| `Space` | Engine cut |
| `←` / `→` | Gimbal — tilt rocket left / right |
| `R` | Reset |

### Viewer (all modes)

| Key / Button | Action |
| --- | --- |
| `Tab` / **SETTINGS** | Open the live settings panel |
| `P` / **PAUSE** | Pause / resume |
| `Esc` | Close settings panel |

### Live settings panel

Every slider applies **immediately** — inject chaos into a running flight:

| Control | Range |
| --- | --- |
| Wind base (manual or auto) | −25 … +25 m/s |
| Gust amplitude | 0 … 15 m/s |
| Fuel (0 / Low / Full / slider) | 0 … 500 kg |
| Max thrust | 0 … 100 % |
| Gravity (Moon / Mars / Earth / slider) | 1.6 … 20 m/s² |
| Main engine breakdown | toggle |
| RCS thruster breakdown | toggle |
| Gimbal actuator jam | toggle |

---

## 🧠 Environment Specification

### Observation (8 values, per 0.04 s control step)

| # | Value | Normalisation |
| --- | --- | --- |
| 0 | `x` — horizontal offset from pad (m) | signed √(x/100) |
| 1 | `y` — altitude (m) | signed √(y/400) |
| 2 | `vx` — horizontal velocity (m/s) | signed √(vx/50) |
| 3 | `vy` — vertical velocity (m/s) | signed √(vy/50) |
| 4 | `θ` — tilt from vertical (rad) | θ / 0.5 |
| 5 | `ω` — pitch rate (rad/s) | ω / 1.0 |
| 6 | fuel remaining | fuel / fuel_max |
| 7 | mission phase (0 = ascent, 1 = descent) | raw flag |

The signed square-root scaling magnifies small values near touchdown, where precision matters most.

### Action (2 continuous values in [-1, 1])

| Output | Meaning |
| --- | --- |
| `a₀` | Throttle = (a₀ + 1) / 2. Engine has a 35 % minimum throttle (below cutoff = off) and a 0.15 s spool-up lag. |
| `a₁` | Gimbal angle, scaled to ±15° with a 90°/s slew limit. When the main engine is off, the same channel fires cold-gas RCS for pitch control. |

### Physics model

| Effect | Details |
| --- | --- |
| Vehicle | 1000 kg dry + 500 kg propellant, 30 kN max thrust (TWR ≈ 2.0 at full tank), Isp 200 s |
| Rotation | Slender-rod inertia `I = m·H²/12`, gimbal torque `−F·sin(φ)·L` |
| Drag | Axial and lateral drag, exponential atmosphere (scale height 2.5 km) |
| Aero torque | Centre of pressure 1.2 m below COM (weathercock stability) |
| Wind | Random steady wind ±12 m/s per episode, AR(1) gusts, shear increasing over the first 150 m |
| Time step | 0.02 s physics × 2 action repeat = 25 Hz policy |
| Faults | Engine cutout · RCS failure · gimbal jam · thrust cap |

### Episode outcomes

| Outcome | Condition |
| --- | --- |
| ✅ **LANDED** | on the pad with `\|x\|<5 m`, `\|vy\|<3 m/s`, `\|vx\|<2 m/s`, `\|θ\|<0.1 rad`, `\|ω\|<0.5 rad/s` |
| 💥 CRASHED | touchdown outside those limits |
| 🚫 OUT OF BOUNDS | `\|x\|>400 m`, climbing above the descent ceiling, or tilt beyond 90° |
| 🛑 NO LIFTOFF | never left the pad |
| ⏱ TIMEOUT | 30 s (stages 1–2) / 70 s (stage 3) elapsed |

---

## 🎯 Reward Design

Dense shaping guides the network; terminal bonuses define success.

| Component | Purpose |
| --- | --- |
| **Potential-based shaping** (γ = 1) | Ascent: steer the *predicted apogee* `y + v²/2g` onto 400 m. Descent: track a braking-profile velocity `v_ref(y)` while cancelling drift and tilt. Telescopes exactly, so it can't be farmed. |
| **Altitude high-water-mark credit** | Permanent reward for height gained during ascent — a failed climb still beats not climbing. |
| **Apogee bonus** | Reward at the ascent→descent switch for accuracy and propellant left for the landing burn. |
| **Landing quality** | Smooth `1/(1+d²)` basin on touchdown speed, drift, tilt and rate — near-misses beat hard crashes. |
| **Time & fuel cost** | Small per-step penalty so stalling never wins. |
| **Crash / timeout / out-of-bounds** | Large negative terminal rewards. |

Rewards are scaled ×0.1 to keep returns small for the value network.

---

## 🎓 Training Pipeline (Curriculum)

Learning launch *and* landing from scratch fails — random exploration crashes long before the agent sees a near-landing state. Three stages fix that:

| Stage | Setup | Goal |
| --- | --- | --- |
| **1 — Landing** | Spawn ~400 m up, ±x offset, falling, slightly tilted | Learn the suicide burn, cancel drift, touch down softly |
| **2 — Ascent** | Spawn on the pad, full tank | Climb to apogee, stay upright, conserve fuel |
| **3 — Full mission** | Pad launch mixed with landing-start episodes | Chain ascent and landing into one continuous flight |

```bash
# Stage 1: landing
python train.py --stage 1 --steps 2000000
cp models/stage1_best/best_model.zip keep/landing_v1.zip

# Stage 2: ascent (warm-start from landing, restore exploration noise)
python train.py --stage 2 --steps 1500000 --load keep/landing_v1.zip \
    --reset-std -0.3 --ent-coef 0.02 --air-start 0.3

# Stage 3: full mission (mix landing starts in to avoid forgetting)
python train.py --stage 3 --steps 3000000 --load models/stage2_final.zip \
    --p-landing 0.4 --x-range 80
```

### `train.py` options

| Flag | Default | Description |
| --- | --- | --- |
| `--stage` | `1` | Curriculum stage (1, 2, 3) |
| `--steps` | `2000000` | Training timesteps |
| `--envs` | `8` | Parallel environments |
| `--load` | – | Warm-start from a saved `.zip` model |
| `--p-landing` | `0.0` | Stage 3: fraction of episodes that start in the landing setup |
| `--x-range` | `50` | ± horizontal spawn offset for landing starts (m) |
| `--air-start` | `0.0` | Fraction of ascent episodes that begin already climbing (exploration aid) |
| `--ent-coef` | `0.005` | PPO entropy coefficient |
| `--reset-std` | – | After `--load`, reset policy log-std to restore exploration |

**PPO setup:** MLP `[128, 128]` for policy and value, learning rate 3e-4, `n_steps` 1024 × 8 envs, batch 512, γ = 0.995, GAE λ = 0.97, evaluated every 25k steps on 20 deterministic pad-start episodes.

---

## 🔬 Diagnostics

| Script | What it does |
| --- | --- |
| `evaluate.py --model … --stage 3` | Watch the agent fly (or `--no-render` for a headless success count) |
| `diagnose.py --model … --stage 1` | Per-episode final state: outcome, position, velocity, tilt, fuel, apogee |
| `probe.py <model.zip>` | Prints the throttle the network chooses on the pad |
| `manual.py` | Keyboard flight sandbox |

---

## 📊 Robustness Results

Stress-tested over 30 flights per scenario with the fault-randomized fine-tune:

| Scenario | Success | Touchdown speed |
| --- | --- | --- |
| Nominal | 100 % | 0.8 m/s |
| Steady wind ±12 m/s | 100 % | 0.8–1.1 m/s |
| Gusts × 3 | 100 % | 0.9 m/s |
| Engine at 90 % thrust | 100 % | 1.1 m/s |
| Engine at 80 % thrust | 100 % | 1.6 m/s |
| RCS thrusters failed | 70 % | 0.8 m/s |
| Landing-only start + 12 m/s wind | 100 % | 0.8 m/s |

---

## 🧪 Lessons Learned

Getting a policy to land was mostly a fight with reward hacking. Each problem below actually happened:

| Symptom | Root cause | Fix |
| --- | --- | --- |
| Rocket climbs and burns all fuel, never lands | Timeout cost the same as a crash | Ceiling above the descent start + explicit timeout penalty |
| Rocket sits on the pad doing nothing | `γ·Φ(s′) − Φ(s)` leaks reward on stationary states | Shaping with γ = 1 so it telescopes |
| Hovers 0.1 m above ground for 30 s | Discounting made a far-off timeout penalty negligible | Longer-horizon value estimates + stronger per-step costs |
| Policy never discovers lift-off | Per-step action noise averages out to no sustained thrust | Altitude high-water-mark credit, air-start episodes, optional launch sequencer |
| Warm-started policy stops exploring | Landing model's action noise had collapsed | `--reset-std` after `--load` |
| Breaks with a weaker engine | Trained only at 100 % thrust | Fine-tune with randomized thrust and RCS faults |

---

## ⚙️ Configuration (`Params` in `rocket_env.py`)

| Parameter | Default | Description |
| --- | --- | --- |
| `m_dry` / `fuel_max` | `1000` / `500` kg | Dry mass / propellant |
| `f_max` | `30000` N | Max thrust |
| `isp` | `200` s | Specific impulse (sets burn rate) |
| `height` | `10` m | Vehicle length (COM-to-engine arm = height / 2) |
| `gimbal_max` / `gimbal_rate` | `15°` / `90°/s` | TVC range and slew rate |
| `min_throttle` / `tau_thr` | `0.35` / `0.15` s | Minimum throttle and spool lag |
| `rcs_torque` | `3500` N·m | Cold-gas pitch torque (engine off) |
| `wind_max` / `gust_amp` | `12` / `5` m/s | Steady wind / gust scale |
| `target_alt` | `400` m | Apogee target |
| `fuel_reserve` | `220` kg | Propellant wanted at apogee for the landing burn |

`RocketEnv` constructor options: `stage`, `render_mode`, `p_landing_start`, `x_range`, `air_start_prob`, `launch_assist_alt`, `wind_enabled`.

---

## 📁 Project Structure

```text
.
├── rocket_env.py    # physics + Gymnasium environment + rewards
├── render.py        # Pygame renderer, HUD, live settings panel
├── train.py         # PPO training (curriculum stages)
├── evaluate.py      # watch / score a trained model
├── diagnose.py      # per-episode failure analysis
├── probe.py         # inspect the pad throttle decision
├── manual.py        # keyboard flight
├── run_all.sh       # full curriculum in one command
├── requirements.txt
├── models/          # trained policies (stage1 / stage2 / stage3)
├── keep/            # saved milestone models
├── screenshots/     # README images
└── runs/            # TensorBoard logs (git-ignored)
```

---

## ⚠️ Known Limitations

- **Apogee accuracy** — the policy lands reliably but does not hit the 400 m target precisely (observed 300–480 m depending on training run). Altitude is rewarded, but the landing objective dominates.
- **Faults are invisible to the policy** — the 8-value observation has no thrust or RCS health input, so failures must be inferred from vehicle response. RCS failure remains the weakest scenario (~70–87 %).
- **2D only** — no roll/yaw, no cross-range, single vehicle.
- **Deterministic nominal start** — pad launches begin from the same state; robustness comes from wind, gusts, and faults rather than random initial conditions.
- **Not a flight-dynamics reference** — parameters are tuned for learnability, not fidelity to a real vehicle.
- **No automated tests yet.**

---

## 🗺 Roadmap

- [ ] Fault randomization built into `train.py` (thrust scale, RCS failure, gimbal jam)
- [ ] Hit the 400 m apogee within ±25 m
- [ ] Expose fault/thrust health to the policy
- [ ] `benchmark.py` / `stress.py` for reproducible evaluation tables
- [ ] Sensor noise and actuator delay
- [ ] Moon / Mars landing scenarios
- [ ] Record demo GIFs from the viewer

---

## 📄 License

MIT — see [LICENSE](LICENSE).
