from dataclasses import dataclass, field
from pathlib import Path
from typing import List


BLOCK_SIZE = 20
BOARD_W = 400
BOARD_H = 400
MARGIN = 20
PANEL_W = 250
WINDOW_W = MARGIN * 2 + BOARD_W + PANEL_W
WINDOW_H = MARGIN * 2 + BOARD_H


class Colors:
    BG = (15, 23, 42)
    BOARD_BG = (17, 24, 39)
    GRID = (30, 41, 59)
    PANEL_BG = (22, 32, 54)
    SNAKE_HEAD = (34, 211, 238)
    SNAKE_BODY = (16, 185, 129)
    SNAKE_BODY_ALT = (5, 150, 105)
    EYE = (15, 23, 42)
    FOOD = (244, 63, 94)
    FOOD_GLOW = (251, 113, 133)
    TEXT_WHITE = (241, 245, 249)
    TEXT_MUTED = (148, 163, 184)
    ACCENT_CYAN = (56, 189, 248)
    ACCENT_GOLD = (250, 204, 21)
    LED_OFF = (51, 65, 85)
    LED_RED = (239, 68, 68)
    LED_GREEN = (16, 185, 129)


@dataclass
class AppConfig:
    total_episodes: int = 1000
    initial_fps: int = 0
    layer_sizes: List[int] = field(default_factory=lambda: [11, 128, 64, 3])
    learning_rate: float = 0.001
    gamma: float = 0.90
    max_memory: int = 50_000
    batch_size: int = 256
    target_sync_every: int = 10
    assets_dir: Path = Path("assets")
    checkpoints_dir: Path = Path("checkpoints")
