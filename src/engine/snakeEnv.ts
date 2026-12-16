export const GRID_COLS = 20;
export const GRID_ROWS = 20;

export enum Direction {
  RIGHT = 0,
  DOWN = 1,
  LEFT = 2,
  UP = 3,
}

export interface Point {
  x: number;
  y: number;
}

export type RelativeActionIndex = 0 | 1 | 2; // 0: Straight, 1: Right, 2: Left

export interface StepResult {
  reward: number;
  done: boolean;
  score: number;
  movedCloserSafely: boolean;
  deathReason: 'none' | 'wall' | 'self' | 'timeout';
}

export const STATE_FEATURE_LABELS = [
  'Danger Straight',
  'Danger Right',
  'Danger Left',
  'Heading Left',
  'Heading Right',
  'Heading Up',
  'Heading Down',
  'Food Left',
  'Food Right',
  'Food Up',
  'Food Down',
] as const;

export class SnakeEnvironment {
  public direction: Direction = Direction.RIGHT;
  public snake: Point[] = [];
  public head: Point = { x: 10, y: 10 };
  public food: Point = { x: 15, y: 10 };
  public score = 0;
  public frameIteration = 0;
  public lastReward = 0;
  public lastDeathReason: 'none' | 'wall' | 'self' | 'timeout' = 'none';

  constructor() {
    this.reset();
  }

  public reset(): void {
    this.direction = Direction.RIGHT;
    const cx = Math.floor(GRID_COLS / 2);
    const cy = Math.floor(GRID_ROWS / 2);
    this.head = { x: cx, y: cy };
    this.snake = [
      { x: cx, y: cy },
      { x: cx - 1, y: cy },
      { x: cx - 2, y: cy },
    ];
    this.score = 0;
    this.frameIteration = 0;
    this.lastReward = 0;
    this.lastDeathReason = 'none';
    this.placeFood();
  }

  private placeFood(): void {
    while (true) {
      const x = Math.floor(Math.random() * GRID_COLS);
      const y = Math.floor(Math.random() * GRID_ROWS);
      const collides = this.snake.some((seg) => seg.x === x && seg.y === y);
      if (!collides) {
        this.food = { x, y };
        return;
      }
    }
  }

  public isWallCollision(pt: Point): boolean {
    return pt.x < 0 || pt.x >= GRID_COLS || pt.y < 0 || pt.y >= GRID_ROWS;
  }

  public isSelfCollision(pt: Point): boolean {
    for (let i = 1; i < this.snake.length; i++) {
      if (this.snake[i].x === pt.x && this.snake[i].y === pt.y) {
        return true;
      }
    }
    return false;
  }

  public isCollision(pt: Point = this.head): boolean {
    return this.isWallCollision(pt) || this.isSelfCollision(pt);
  }

  /**
   * Computes the 11-feature binary state vector:
   * [danger_straight, danger_right, danger_left,
   *  dir_left, dir_right, dir_up, dir_down,
   *  food_left, food_right, food_up, food_down]
   */
  public getState(): Float32Array {
    const h = this.head;
    const ptL: Point = { x: h.x - 1, y: h.y };
    const ptR: Point = { x: h.x + 1, y: h.y };
    const ptU: Point = { x: h.x, y: h.y - 1 };
    const ptD: Point = { x: h.x, y: h.y + 1 };

    const dirL = this.direction === Direction.LEFT;
    const dirR = this.direction === Direction.RIGHT;
    const dirU = this.direction === Direction.UP;
    const dirD = this.direction === Direction.DOWN;

    const dangerStraight =
      (dirR && this.isCollision(ptR)) ||
      (dirL && this.isCollision(ptL)) ||
      (dirU && this.isCollision(ptU)) ||
      (dirD && this.isCollision(ptD));

    const dangerRight =
      (dirU && this.isCollision(ptR)) ||
      (dirD && this.isCollision(ptL)) ||
      (dirL && this.isCollision(ptU)) ||
      (dirR && this.isCollision(ptD));

    const dangerLeft =
      (dirD && this.isCollision(ptR)) ||
      (dirU && this.isCollision(ptL)) ||
      (dirR && this.isCollision(ptU)) ||
      (dirL && this.isCollision(ptD));

    return new Float32Array([
      dangerStraight ? 1 : 0,
      dangerRight ? 1 : 0,
      dangerLeft ? 1 : 0,
      dirL ? 1 : 0,
      dirR ? 1 : 0,
      dirU ? 1 : 0,
      dirD ? 1 : 0,
      this.food.x < h.x ? 1 : 0,
      this.food.x > h.x ? 1 : 0,
      this.food.y < h.y ? 1 : 0,
      this.food.y > h.y ? 1 : 0,
    ]);
  }

  private manhattanDist(): number {
    return Math.abs(this.head.x - this.food.x) + Math.abs(this.head.y - this.food.y);
  }

  private move(actionIndex: RelativeActionIndex): void {
    // Clockwise: RIGHT (0) -> DOWN (1) -> LEFT (2) -> UP (3)
    if (actionIndex === 1) {
      this.direction = ((this.direction + 1) % 4) as Direction;
    } else if (actionIndex === 2) {
      this.direction = ((this.direction + 3) % 4) as Direction;
    }

    let { x, y } = this.head;
    if (this.direction === Direction.RIGHT) x += 1;
    else if (this.direction === Direction.LEFT) x -= 1;
    else if (this.direction === Direction.DOWN) y += 1;
    else if (this.direction === Direction.UP) y -= 1;

    this.head = { x, y };
  }

  public step(actionIndex: RelativeActionIndex): StepResult {
    this.frameIteration += 1;
    const prevDist = this.manhattanDist();

    this.move(actionIndex);
    this.snake.unshift(this.head);

    const wallHit = this.isWallCollision(this.head);
    const selfHit = !wallHit && this.isSelfCollision(this.head);
    const timedOut = this.frameIteration > 100 * this.snake.length;

    if (wallHit || selfHit || timedOut) {
      this.lastReward = -10.0;
      this.lastDeathReason = wallHit ? 'wall' : selfHit ? 'self' : 'timeout';
      return {
        reward: -10.0,
        done: true,
        score: this.score,
        movedCloserSafely: false,
        deathReason: this.lastDeathReason,
      };
    }

    let reward = 0;
    let movedCloserSafely = false;

    if (this.head.x === this.food.x && this.head.y === this.food.y) {
      this.score += 1;
      reward = 10.0;
      movedCloserSafely = true;
      this.placeFood();
    } else {
      this.snake.pop();
      const newDist = this.manhattanDist();
      if (newDist < prevDist) {
        reward = 0.1;
        movedCloserSafely = true;
      } else {
        reward = -0.15;
      }
    }

    this.lastReward = reward;
    return {
      reward,
      done: false,
      score: this.score,
      movedCloserSafely,
      deathReason: 'none',
    };
  }
}
