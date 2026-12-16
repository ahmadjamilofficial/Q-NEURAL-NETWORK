import os
import random
from enum import Enum
from collections import namedtuple
import numpy as np
import pygame

from snake_ai.config import (
    BLOCK_SIZE,
    BOARD_H,
    BOARD_W,
    Colors,
    MARGIN,
    PANEL_W,
    WINDOW_H,
    WINDOW_W,
)


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x, y")


class SnakeGameAI:
    def __init__(self, fps=0, render_every=1):
        pygame.init()
        pygame.display.set_caption("Snake AI — Scratch Neural Network App")
        self.display = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("consolas,dejavusansmono,monospace", 18, bold=True)
        self.font_main = pygame.font.SysFont("consolas,dejavusansmono,monospace", 14)
        self.font_small = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)

        self.fps = fps
        self.render_every = render_every
        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        start_x = (BOARD_W // 2 // BLOCK_SIZE) * BLOCK_SIZE
        start_y = (BOARD_H // 2 // BLOCK_SIZE) * BLOCK_SIZE
        self.head = Point(start_x, start_y)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def _place_food(self):
        cols = BOARD_W // BLOCK_SIZE
        rows = BOARD_H // BLOCK_SIZE
        while True:
            x = random.randint(0, cols - 1) * BLOCK_SIZE
            y = random.randint(0, rows - 1) * BLOCK_SIZE
            candidate = Point(x, y)
            if candidate not in self.snake:
                self.food = candidate
                break

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x >= BOARD_W or pt.x < 0 or pt.y >= BOARD_H or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def get_state(self):
        head = self.head
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        danger_straight = (
            (dir_r and self.is_collision(point_r))
            or (dir_l and self.is_collision(point_l))
            or (dir_u and self.is_collision(point_u))
            or (dir_d and self.is_collision(point_d))
        )
        danger_right = (
            (dir_u and self.is_collision(point_r))
            or (dir_d and self.is_collision(point_l))
            or (dir_l and self.is_collision(point_u))
            or (dir_r and self.is_collision(point_d))
        )
        danger_left = (
            (dir_d and self.is_collision(point_r))
            or (dir_u and self.is_collision(point_l))
            or (dir_r and self.is_collision(point_u))
            or (dir_l and self.is_collision(point_d))
        )

        state = [
            int(danger_straight),
            int(danger_right),
            int(danger_left),
            int(dir_l),
            int(dir_r),
            int(dir_u),
            int(dir_d),
            int(self.food.x < self.head.x),
            int(self.food.x > self.head.x),
            int(self.food.y < self.head.y),
            int(self.food.y > self.head.y),
        ]
        return np.array(state, dtype=np.float32)

    def _manhattan_dist(self):
        return abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)

    def play_step(self, action, telemetry=None):
        self.frame_iteration += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit("Application closed by user.")
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    self.fps = 15
                    self.render_every = 1
                elif event.key == pygame.K_2:
                    self.fps = 60
                    self.render_every = 1
                elif event.key == pygame.K_3:
                    self.fps = 0
                    self.render_every = 1
                elif event.key == pygame.K_4:
                    self.fps = 0
                    self.render_every = 5

        prev_dist = self._manhattan_dist()
        self._move(action)
        self.snake.insert(0, self.head)

        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            reward = -10.0
            self._update_ui(telemetry)
            return reward, True, self.score, False

        moved_closer_safely = False
        if self.head == self.food:
            self.score += 1
            reward = 10.0
            moved_closer_safely = True
            self._place_food()
        else:
            self.snake.pop()
            new_dist = self._manhattan_dist()
            if new_dist < prev_dist:
                reward = 0.1
                moved_closer_safely = True
            else:
                reward = -0.15

        if self.frame_iteration % self.render_every == 0:
            self._update_ui(telemetry)

        if self.fps > 0:
            self.clock.tick(self.fps)

        return reward, False, self.score, moved_closer_safely

    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            new_dir = clock_wise[(idx + 1) % 4]
        else:
            new_dir = clock_wise[(idx - 1) % 4]

        self.direction = new_dir
        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(x, y)

    def _draw_head_eyes(self, sx, sy):
        if self.direction == Direction.RIGHT:
            eyes = [(sx + 14, sy + 5), (sx + 14, sy + 14)]
        elif self.direction == Direction.LEFT:
            eyes = [(sx + 5, sy + 5), (sx + 5, sy + 14)]
        elif self.direction == Direction.UP:
            eyes = [(sx + 5, sy + 5), (sx + 14, sy + 5)]
        else:
            eyes = [(sx + 5, sy + 14), (sx + 14, sy + 14)]
        for ex, ey in eyes:
            pygame.draw.circle(self.display, Colors.EYE, (ex, ey), 2)

    def _update_ui(self, telemetry=None):
        self.display.fill(Colors.BG)

        board_rect = pygame.Rect(MARGIN, MARGIN, BOARD_W, BOARD_H)
        pygame.draw.rect(self.display, Colors.BOARD_BG, board_rect)
        for gx in range(MARGIN, MARGIN + BOARD_W + 1, BLOCK_SIZE):
            pygame.draw.line(self.display, Colors.GRID, (gx, MARGIN), (gx, MARGIN + BOARD_H))
        for gy in range(MARGIN, MARGIN + BOARD_H + 1, BLOCK_SIZE):
            pygame.draw.line(self.display, Colors.GRID, (MARGIN, gy), (MARGIN + BOARD_W, gy))
        pygame.draw.rect(self.display, Colors.ACCENT_CYAN, board_rect, 2)

        fx = MARGIN + self.food.x
        fy = MARGIN + self.food.y
        pygame.draw.rect(self.display, Colors.FOOD_GLOW, (fx + 2, fy + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4), border_radius=6)
        pygame.draw.rect(self.display, Colors.FOOD, (fx + 4, fy + 4, BLOCK_SIZE - 8, BLOCK_SIZE - 8), border_radius=4)

        for idx, pt in enumerate(self.snake):
            sx = MARGIN + pt.x
            sy = MARGIN + pt.y
            if idx == 0:
                pygame.draw.rect(self.display, Colors.SNAKE_HEAD, (sx + 1, sy + 1, BLOCK_SIZE - 2, BLOCK_SIZE - 2), border_radius=5)
                self._draw_head_eyes(sx, sy)
            else:
                color = Colors.SNAKE_BODY if idx % 2 == 1 else Colors.SNAKE_BODY_ALT
                pygame.draw.rect(self.display, color, (sx + 2, sy + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4), border_radius=4)

        px = MARGIN + BOARD_W + 16
        py = MARGIN
        panel_rect = pygame.Rect(px, py, PANEL_W - 16, BOARD_H)
        pygame.draw.rect(self.display, Colors.PANEL_BG, panel_rect, border_radius=8)
        pygame.draw.rect(self.display, Colors.GRID, panel_rect, 2, border_radius=8)

        t = telemetry or {}
        d_s, d_r, d_l = t.get("danger_flags", (0, 0, 0))
        act_idx = t.get("action_idx", 0)

        lines = [
            ("SCRATCH DQN AI", self.font_title, Colors.ACCENT_CYAN),
            (f"Mode: {t.get('mode', 'TRAINING')}", self.font_main, Colors.ACCENT_GOLD),
            ("", self.font_small, Colors.TEXT_MUTED),
            (f"Run:      {t.get('episode', 0)}/{t.get('total_episodes', 1000)}", self.font_main, Colors.TEXT_WHITE),
            (f"Score:    {self.score}", self.font_main, Colors.TEXT_WHITE),
            (f"Record:   {t.get('record', 0)}", self.font_main, Colors.ACCENT_GOLD),
            (f"Mean 50:  {t.get('mean_score', 0.0):.2f}", self.font_main, Colors.TEXT_WHITE),
            ("", self.font_small, Colors.TEXT_MUTED),
            (f"Accuracy: {t.get('accuracy', 0.0):.1f}%", self.font_main, Colors.LED_GREEN),
            (f"Epsilon:  {t.get('epsilon', 1.0):.3f}", self.font_main, Colors.TEXT_WHITE),
            (f"Loss:     {t.get('loss', 0.0):.4f}", self.font_main, Colors.TEXT_WHITE),
        ]

        y_cursor = py + 14
        for text, font, color in lines:
            if text:
                self.display.blit(font.render(text, True, color), (px + 14, y_cursor))
            y_cursor += 18

        y_cursor += 6
        self.display.blit(self.font_small.render("DANGER SENSORS:", True, Colors.ACCENT_CYAN), (px + 14, y_cursor))
        y_cursor += 18
        for i, (label, active) in enumerate([("STR", d_s), ("RGT", d_r), ("LFT", d_l)]):
            bx = px + 14 + i * 68
            box_col = Colors.LED_RED if active else Colors.LED_OFF
            pygame.draw.rect(self.display, box_col, (bx, y_cursor, 60, 22), border_radius=4)
            self.display.blit(self.font_small.render(label, True, Colors.TEXT_WHITE), (bx + 18, y_cursor + 4))

        y_cursor += 32
        self.display.blit(self.font_small.render("CHOSEN ACTION:", True, Colors.ACCENT_CYAN), (px + 14, y_cursor))
        y_cursor += 18
        for i, label in enumerate(["STR", "RGT", "LFT"]):
            bx = px + 14 + i * 68
            box_col = Colors.ACCENT_CYAN if i == act_idx else Colors.LED_OFF
            txt_col = Colors.BG if i == act_idx else Colors.TEXT_MUTED
            pygame.draw.rect(self.display, box_col, (bx, y_cursor, 60, 22), border_radius=4)
            self.display.blit(self.font_small.render(label, True, txt_col), (bx + 18, y_cursor + 4))

        y_cursor += 36
        for hint in [
            "SPEED KEYS:",
            "[1] Watch (15 FPS)",
            "[2] Fast  (60 FPS)",
            "[3] Turbo (Live Max)",
            "[4] Hyper (Skip-Frame)",
        ]:
            self.display.blit(self.font_small.render(hint, True, Colors.TEXT_MUTED), (px + 14, y_cursor))
            y_cursor += 15

        pygame.display.flip()

    def save_screenshot(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        pygame.image.save(self.display, str(filepath))
