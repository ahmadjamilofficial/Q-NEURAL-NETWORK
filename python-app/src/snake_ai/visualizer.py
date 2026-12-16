import os
import matplotlib.pyplot as plt


class LiveTrainingVisualizer:
    """Non-blocking Line2D Matplotlib dashboard for live RL telemetry."""

    def __init__(self, total_episodes=1000):
        plt.ion()
        plt.style.use("dark_background")

        self.total_episodes = total_episodes
        self.fig, self.axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=110)
        self.fig.patch.set_facecolor("#0f172a")
        self.fig.suptitle(
            f"Snake AI — Scratch Neural Network Live Dashboard ({total_episodes} Runs)",
            fontsize=13,
            fontweight="bold",
            color="#38bdf8",
        )

        self.ax_score, self.ax_acc, self.ax_loss = self.axes
        self.ax_eps = self.ax_loss.twinx()

        for ax in (self.ax_score, self.ax_acc, self.ax_loss):
            ax.set_facecolor("#111827")
            ax.grid(True, linestyle="--", alpha=0.25)

        (self.line_score,) = self.ax_score.plot([], [], color="#38bdf8", alpha=0.35, lw=1.0, label="Score")
        (self.line_mean_score,) = self.ax_score.plot([], [], color="#facc15", lw=2.2, label="Mean (50)")
        self.ax_score.set_title("Game Score Progress", color="#f1f5f9", fontsize=11)
        self.ax_score.set_xlabel("Episode (Run)")
        self.ax_score.set_ylabel("Food Eaten")
        self.ax_score.legend(loc="upper left", fontsize=8)

        (self.line_acc,) = self.ax_acc.plot([], [], color="#10b981", alpha=0.30, lw=1.0, label="Run Accuracy")
        (self.line_mean_acc,) = self.ax_acc.plot([], [], color="#22d3ee", lw=2.2, label="Mean Accuracy (50)")
        self.ax_acc.set_ylim(0, 100)
        self.ax_acc.set_title("AI Accuracy Index (%)", color="#f1f5f9", fontsize=11)
        self.ax_acc.set_xlabel("Episode (Run)")
        self.ax_acc.set_ylabel("Accuracy (%)")
        self.ax_acc.legend(loc="lower right", fontsize=8)

        (self.line_loss,) = self.ax_loss.plot([], [], color="#f43f5e", lw=1.4, label="TD Loss (MSE)")
        (self.line_eps,) = self.ax_eps.plot([], [], color="#a78bfa", lw=1.8, linestyle="--", label="Epsilon")
        self.ax_loss.set_title("Loss & Exploration Decay", color="#f1f5f9", fontsize=11)
        self.ax_loss.set_xlabel("Episode (Run)")
        self.ax_loss.set_ylabel("MSE Loss", color="#f43f5e")
        self.ax_eps.set_ylabel("Epsilon", color="#a78bfa")
        self.ax_eps.set_ylim(0, 1.05)

        lines = [self.line_loss, self.line_eps]
        self.ax_loss.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.show(block=False)
        plt.pause(0.05)

    def update(self, episodes, scores, mean_scores, accuracies, mean_accuracies, losses, epsilons):
        self.line_score.set_data(episodes, scores)
        self.line_mean_score.set_data(episodes, mean_scores)
        self.line_acc.set_data(episodes, accuracies)
        self.line_mean_acc.set_data(episodes, mean_accuracies)
        self.line_loss.set_data(episodes, losses)
        self.line_eps.set_data(episodes, epsilons)

        x_max = max(10, len(episodes))
        for ax in (self.ax_score, self.ax_acc, self.ax_loss):
            ax.set_xlim(1, x_max)

        self.ax_score.set_ylim(0, max(5, max(scores) + 2))
        self.ax_loss.set_ylim(0, max(0.5, max(losses) * 1.1))

        if plt.fignum_exists(self.fig.number):
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.001)

    def save_graph(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.fig.savefig(str(filepath), dpi=200, facecolor=self.fig.get_facecolor())
