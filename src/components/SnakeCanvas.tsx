import React, { useEffect, useRef } from 'react';
import { Direction, GRID_COLS, GRID_ROWS, Point } from '../engine/snakeEnv';

interface SnakeCanvasProps {
  snake: Point[];
  food: Point;
  direction: Direction;
  dangerFlags: [number, number, number];
  showSensors: boolean;
  canvasRef?: React.RefObject<HTMLCanvasElement | null>;
}

const LOGICAL_SIZE = 440;
const CELL = LOGICAL_SIZE / GRID_COLS;

export const SnakeCanvas: React.FC<SnakeCanvasProps> = ({
  snake,
  food,
  direction,
  dangerFlags,
  showSensors,
  canvasRef,
}) => {
  const internalRef = useRef<HTMLCanvasElement | null>(null);
  const activeRef = canvasRef ?? internalRef;

  useEffect(() => {
    const canvas = activeRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== LOGICAL_SIZE * dpr || canvas.height !== LOGICAL_SIZE * dpr) {
      canvas.width = LOGICAL_SIZE * dpr;
      canvas.height = LOGICAL_SIZE * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background
    ctx.fillStyle = '#0B1220';
    ctx.fillRect(0, 0, LOGICAL_SIZE, LOGICAL_SIZE);

    // Grid lines
    ctx.strokeStyle = '#172236';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= GRID_COLS; i++) {
      const pos = i * CELL;
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, LOGICAL_SIZE);
    }
    for (let j = 0; j <= GRID_ROWS; j++) {
      const pos = j * CELL;
      ctx.moveTo(0, pos);
      ctx.lineTo(LOGICAL_SIZE, pos);
    }
    ctx.stroke();

    // Food glow + core
    const fx = food.x * CELL;
    const fy = food.y * CELL;
    ctx.fillStyle = 'rgba(244, 63, 94, 0.28)';
    ctx.beginPath();
    ctx.roundRect(fx + 1, fy + 1, CELL - 2, CELL - 2, 6);
    ctx.fill();

    ctx.fillStyle = '#F43F5E';
    ctx.beginPath();
    ctx.roundRect(fx + 4, fy + 4, CELL - 8, CELL - 8, 4);
    ctx.fill();

    // Optional sensor rays from snake head
    if (showSensors && snake.length > 0) {
      const head = snake[0];
      const cx = head.x * CELL + CELL / 2;
      const cy = head.y * CELL + CELL / 2;

      const dirs = [
        direction, // straight
        ((direction + 1) % 4) as Direction, // right
        ((direction + 3) % 4) as Direction, // left
      ];

      dirs.forEach((d, idx) => {
        const isDanger = dangerFlags[idx] === 1;
        let dx = 0;
        let dy = 0;
        if (d === Direction.RIGHT) dx = 1;
        else if (d === Direction.LEFT) dx = -1;
        else if (d === Direction.DOWN) dy = 1;
        else dy = -1;

        const tx = cx + dx * CELL;
        const ty = cy + dy * CELL;

        ctx.strokeStyle = isDanger ? 'rgba(244, 63, 94, 0.9)' : 'rgba(56, 189, 248, 0.45)';
        ctx.lineWidth = isDanger ? 2.5 : 1.5;
        ctx.setLineDash(isDanger ? [] : [3, 3]);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = isDanger ? '#F43F5E' : '#38BDF8';
        ctx.beginPath();
        ctx.arc(tx, ty, isDanger ? 4 : 2.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Snake segments (draw tail -> head)
    for (let i = snake.length - 1; i >= 0; i--) {
      const seg = snake[i];
      const sx = seg.x * CELL;
      const sy = seg.y * CELL;

      if (i === 0) {
        ctx.fillStyle = '#22D3EE';
        ctx.beginPath();
        ctx.roundRect(sx + 1, sy + 1, CELL - 2, CELL - 2, 5);
        ctx.fill();

        // Directional eyes
        ctx.fillStyle = '#0B1120';
        let eye1: [number, number];
        let eye2: [number, number];
        if (direction === Direction.RIGHT) {
          eye1 = [sx + CELL - 6, sy + 6];
          eye2 = [sx + CELL - 6, sy + CELL - 6];
        } else if (direction === Direction.LEFT) {
          eye1 = [sx + 6, sy + 6];
          eye2 = [sx + 6, sy + CELL - 6];
        } else if (direction === Direction.UP) {
          eye1 = [sx + 6, sy + 6];
          eye2 = [sx + CELL - 6, sy + 6];
        } else {
          eye1 = [sx + 6, sy + CELL - 6];
          eye2 = [sx + CELL - 6, sy + CELL - 6];
        }

        ctx.beginPath();
        ctx.arc(eye1[0], eye1[1], 2.2, 0, Math.PI * 2);
        ctx.arc(eye2[0], eye2[1], 2.2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = i % 2 === 1 ? '#10B981' : '#059669';
        ctx.beginPath();
        ctx.roundRect(sx + 2, sy + 2, CELL - 4, CELL - 4, 4);
        ctx.fill();
      }
    }

    ctx.restore();
  }, [snake, food, direction, dangerFlags, showSensors, activeRef]);

  return (
    <canvas
      ref={activeRef}
      className="w-full max-w-[440px] aspect-square rounded-lg border border-slate-700/80 bg-[#0B1220] block"
      aria-label="Live Snake AI simulation board"
    />
  );
};
