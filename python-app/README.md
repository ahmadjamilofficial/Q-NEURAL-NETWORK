# Scratch Snake AI — Self-Learning Neural Network App

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![NumPy](https://img.shields.io/badge/Neural%20Net-Pure%20NumPy-013243?logo=numpy)
![Pygame](https://img.shields.io/badge/UI-Pygame-green)
![Tests](https://img.shields.io/badge/Tests-unittest%20%2F%20CI-brightgreen)

A complete **self-learning Snake AI application** powered by a **Neural Network built 100% from scratch in NumPy** (zero PyTorch or TensorFlow). Starting from random weights (`0` knowledge), the agent trains across **1,000 runs** using Deep Q-Learning while rendering a live Pygame arena and a live Matplotlib accuracy dashboard.

---

## Live App & Training Dashboard

> *Running `python run.py` automatically captures and updates `assets/gameplay.png` and `assets/training_graph.png` (or export them directly from the interactive web lab).*

| Live Snake Arena & Sensor HUD | 1,000-Run Live Training Dashboard |
| :---: | :---: |
| ![Live Snake AI Gameplay](assets/gameplay.png) | ![Live Training Graph](assets/training_graph.png) |
| *Real-time board with danger LEDs (`STR/RGT/LFT`), chosen action, score, and accuracy.* | *200-DPI dashboard tracking Score, Mean-50 Score, Accuracy Index (%), TD Loss, and Epsilon.* |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch 1,000-run training + live game + live accuracy graph
python run.py
```

### Optional CLI Modes
```bash
# Install as an editable package & run via CLI entry point
pip install -e .
snake-ai

# Watch saved best model immediately (skip training)
python run.py --eval-only

# Run unit tests
python -m unittest discover -s tests -v
```

### Live Keyboard Speed Controls
Inside the Pygame window at any time:
* **`1`** — **Watch Mode** (`15 FPS`)
* **`2`** — **Fast Mode** (`60 FPS`)
* **`3`** — **Turbo Live** (`Uncapped FPS`, default)
* **`4`** — **Hyper Mode** (`Skip-Frame` rendering for maximum training speed)

---

## Core Concepts Explained

### 1. Complete Scratch Neural Network (`src/snake_ai/neural_net.py`)
Every operation is written manually in pure NumPy:
* **Architecture:** `11 Inputs → 128 (ReLU) → 64 (ReLU) → 3 (Linear Q-Values)`
* **He Initialization:** Scales weights by $\sqrt{2 / n_{\text{in}}}$ for stable ReLU gradients.
* **MSE Loss & Backpropagation:** Computes analytical gradients via chain rule with $\pm 5.0$ gradient clipping.
* **Adam Optimizer:** Bias-corrected first and second moment updates ($m_t, v_t$) implemented from scratch.

### 2. State Space (`11 Binary Features`) & Actions (`3 Relative Directions`)
* **Danger Sensors (`0–2`):** `[danger_straight, danger_right, danger_left]`
* **Heading (`3–6`):** `[dir_left, dir_right, dir_up, dir_down]`
* **Food Direction (`7–10`):** `[food_left, food_right, food_up, food_down]`
* **Relative Actions:** `[1, 0, 0]` (Straight), `[0, 1, 0]` (Right), `[0, 0, 1]` (Left).

### 3. Reward System
| Event | Reward | Purpose |
| :--- | :---: | :--- |
| **Food Eaten** | `+10.0` | Primary reinforcement & score increase |
| **Wall / Self Collision** | `-10.0` | Penalizes fatal moves |
| **Loop Timeout** | `-10.0` | Prevents infinite circling (`steps > 100 × length`) |
| **Closer to Food (Safe)** | `+0.10` | Encourages efficient pathing |
| **Away from Food** | `-0.15` | Net negative (`+0.10 - 0.15 = -0.05`) blocks oscillation farming |

### 4. Deep Q-Learning & AI Accuracy Index
* Uses a `50,000`-transition **Experience Replay Buffer** (`batch_size = 256`) and periodic **Target Network Sync** every `10` episodes.
* **AI Accuracy Index (`0–100%`):**
  $$\text{Accuracy Index} = 0.5 \times \left(\frac{100}{1 + \text{TD\_Loss}}\right) + 0.5 \times \left(100 \times \frac{\text{Safe Food-Seeking Steps}}{\text{Total Steps}}\right)$$
