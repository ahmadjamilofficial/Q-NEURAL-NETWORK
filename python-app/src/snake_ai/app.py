import argparse
import numpy as np

from snake_ai.agent import DQNAgent
from snake_ai.config import AppConfig
from snake_ai.environment import SnakeGameAI
from snake_ai.visualizer import LiveTrainingVisualizer


def run_showcase(game: SnakeGameAI, agent: DQNAgent, config: AppConfig, record: int, mean_score: float, accuracy: float, last_loss: float):
    best_path = config.checkpoints_dir / "best_model.npz"
    if best_path.exists():
        agent.policy_net.load(best_path)

    game.fps = 18
    game.render_every = 1
    print("\nEntering Live AI Showcase Mode (Epsilon = 0)... Close game window to exit.")

    while True:
        game.reset()
        done = False
        while not done:
            state = game.get_state()
            move = agent.get_action(state, eval_mode=True)
            action_idx = int(np.argmax(move))
            telemetry = {
                "mode": "AI SHOWCASE",
                "episode": config.total_episodes,
                "total_episodes": config.total_episodes,
                "record": record,
                "mean_score": mean_score,
                "accuracy": accuracy,
                "epsilon": 0.0,
                "loss": last_loss,
                "danger_flags": (int(state[0]), int(state[1]), int(state[2])),
                "action_idx": action_idx,
            }
            _, done, score, _ = game.play_step(move, telemetry)
            if score >= record and score > 0:
                game.save_screenshot(config.assets_dir / "gameplay.png")


def run_training(config: AppConfig):
    config.assets_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    game = SnakeGameAI(fps=config.initial_fps, render_every=1)
    agent = DQNAgent(config)
    visualizer = LiveTrainingVisualizer(total_episodes=config.total_episodes)

    episodes, scores, mean_scores = [], [], []
    accuracies, mean_accuracies = [], []
    losses, epsilons = [], []
    record = 0

    print(f"Starting {config.total_episodes}-run scratch neural network training...")
    print("Speed keys inside Pygame window: [1]=15 FPS, [2]=60 FPS, [3]=Turbo Live, [4]=Hyper Skip-Frame\n")

    try:
        while agent.n_games < config.total_episodes:
            game.reset()
            agent.update_epsilon()

            step_losses = []
            safe_progress_steps = 0
            total_steps = 0
            done = False

            while not done:
                state_old = game.get_state()
                final_move = agent.get_action(state_old, eval_mode=False)
                action_idx = int(np.argmax(final_move))

                telemetry = {
                    "mode": "TRAINING",
                    "episode": agent.n_games + 1,
                    "total_episodes": config.total_episodes,
                    "record": record,
                    "mean_score": mean_scores[-1] if mean_scores else 0.0,
                    "accuracy": mean_accuracies[-1] if mean_accuracies else 0.0,
                    "epsilon": agent.epsilon,
                    "loss": losses[-1] if losses else 0.0,
                    "danger_flags": (int(state_old[0]), int(state_old[1]), int(state_old[2])),
                    "action_idx": action_idx,
                }

                reward, done, score, moved_closer_safely = game.play_step(final_move, telemetry)
                state_new = game.get_state()

                step_loss = agent.train_short_memory(state_old, final_move, reward, state_new, done)
                agent.remember(state_old, final_move, reward, state_new, done)

                step_losses.append(step_loss)
                total_steps += 1
                if moved_closer_safely:
                    safe_progress_steps += 1

            agent.n_games += 1
            replay_loss = agent.train_long_memory()
            avg_loss = float(np.mean(step_losses)) * 0.5 + replay_loss * 0.5

            gameplay_shot = config.assets_dir / "gameplay.png"
            if score > record or not gameplay_shot.exists():
                if score > record:
                    record = score
                    agent.policy_net.save(config.checkpoints_dir / "best_model.npz")
                game.save_screenshot(gameplay_shot)

            accuracy = agent.compute_accuracy_index(avg_loss, safe_progress_steps, total_steps)

            episodes.append(agent.n_games)
            scores.append(score)
            accuracies.append(accuracy)
            losses.append(avg_loss)
            epsilons.append(agent.epsilon)

            mean_score_50 = float(np.mean(scores[-50:]))
            mean_acc_50 = float(np.mean(accuracies[-50:]))
            mean_scores.append(mean_score_50)
            mean_accuracies.append(mean_acc_50)

            visualizer.update(
                episodes, scores, mean_scores, accuracies, mean_accuracies, losses, epsilons
            )

            if agent.n_games % 25 == 0 or agent.n_games == 1:
                print(
                    f"Run {agent.n_games:4d}/{config.total_episodes} | "
                    f"Score: {score:2d} (Best: {record:2d}, Mean50: {mean_score_50:5.2f}) | "
                    f"Accuracy: {accuracy:5.1f}% (Mean50: {mean_acc_50:5.1f}%) | "
                    f"Loss: {avg_loss:.4f} | Eps: {agent.epsilon:.3f}"
                )

            if agent.n_games % 100 == 0:
                visualizer.save_graph(config.assets_dir / "training_graph.png")

        visualizer.save_graph(config.assets_dir / "training_graph.png")
        agent.policy_net.save(config.checkpoints_dir / "final_model.npz")

        print(f"\n=== Training Complete ({config.total_episodes} Runs) ===")
        print(f"Best Score:          {record}")
        print(f"Final Mean50 Score:  {mean_scores[-1]:.2f}")
        print(f"Final Accuracy Idx:  {mean_accuracies[-1]:.2f}%")

        run_showcase(game, agent, config, record, mean_scores[-1], mean_accuracies[-1], losses[-1])

    except SystemExit as exc:
        print(exc)


def main():
    parser = argparse.ArgumentParser(description="Snake Scratch AI Application")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of training runs (default: 1000)")
    parser.add_argument("--fps", type=int, default=0, help="Initial FPS (0=Turbo, 60=Fast, 15=Watch)")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and watch saved best_model.npz")
    args = parser.parse_args()

    config = AppConfig(total_episodes=args.episodes, initial_fps=args.fps)

    if args.eval_only:
        game = SnakeGameAI(fps=18, render_every=1)
        agent = DQNAgent(config)
        try:
            run_showcase(game, agent, config, record=0, mean_score=0.0, accuracy=0.0, last_loss=0.0)
        except SystemExit as exc:
            print(exc)
    else:
        run_training(config)
