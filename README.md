# Scratch Snake AI — Interactive Lab & Python Codebase

A complete, self-learning **Snake AI** built on a **neural network implemented completely from scratch** (no PyTorch, TensorFlow, or external ML libraries). This repository includes both:

1. **Interactive Web Application (`src/`)** — Run 1,000-episode Deep Q-Learning live in the browser with real-time gameplay canvas, 11-feature danger/food sensor telemetry, neural Q-value inspection, live Score / Accuracy Index / Loss graphs, and one-click PNG & ZIP export.
2. **Standalone Python Application (`python-app/`)** — Modular Python package (`src/snake_ai/`) with Pygame arena, pure NumPy neural network, Matplotlib dashboard, unit tests, and GitHub Actions CI.

---

## Run the Web Lab

```bash
npm install
npm run dev
```

## Run the Standalone Python App

```bash
cd python-app
pip install -r requirements.txt
python run.py
```

### Live Controls
- **Watch (`15 FPS`)** — Inspect individual turns and Q-value decisions.
- **Fast (`60 FPS`)** — Smooth real-time training observation.
- **Turbo / Hyper** — Rapidly complete all 1,000 runs while updating live telemetry graphs, then transition into **AI Showcase Mode** (`Epsilon = 0`).

---

## Core Architecture

- **Scratch Neural Network (`11 → 128 → 64 → 3`)**: He initialization, ReLU hidden layers, linear Q-value outputs, MSE loss, analytical backpropagation, gradient clipping, and Adam optimizer (`m_t`, `v_t`).
- **11-Feature State Vector**: `[danger_straight, danger_right, danger_left, dir_left, dir_right, dir_up, dir_down, food_left, food_right, food_up, food_down]`.
- **Relative Steering Actions**: `Straight`, `Right` (90° CW), `Left` (90° CCW).
- **Reward System**: `+10.0` food eaten, `-10.0` collision/timeout, `+0.10` moving safely toward food, `-0.15` moving away.
- **AI Accuracy Index (`0–100%`)**: Combines Q-value prediction confidence (`100 / (1 + TD_Loss)`) and safe food-seeking navigation accuracy (`100 * safe_steps / total_steps`).
