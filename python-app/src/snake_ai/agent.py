import random
from collections import deque
import numpy as np

from snake_ai.config import AppConfig
from snake_ai.neural_net import ScratchNeuralNetwork


class DQNAgent:
    def __init__(self, config: AppConfig):
        self.config = config
        self.n_games = 0
        self.epsilon = 1.0
        self.memory = deque(maxlen=config.max_memory)

        self.policy_net = ScratchNeuralNetwork(config.layer_sizes, learning_rate=config.learning_rate)
        self.target_net = ScratchNeuralNetwork(config.layer_sizes, learning_rate=config.learning_rate)
        self.target_net.copy_weights_from(self.policy_net)

    def update_epsilon(self):
        decay_horizon = max(1, int(self.config.total_episodes * 0.45))
        self.epsilon = max(0.01, 1.0 - (self.n_games / decay_horizon))

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def get_action(self, state, eval_mode=False):
        final_move = [0, 0, 0]
        if not eval_mode and random.random() < self.epsilon:
            move_idx = random.randint(0, 2)
        else:
            q_values = self.policy_net.predict(state)[0]
            move_idx = int(np.argmax(q_values))

        final_move[move_idx] = 1
        return final_move

    def train_short_memory(self, state, action, reward, next_state, done):
        target = self.policy_net.predict(state).copy()
        action_idx = int(np.argmax(action))

        if done:
            q_new = reward
        else:
            next_q = self.target_net.predict(next_state)[0]
            q_new = reward + self.config.gamma * float(np.max(next_q))

        target[0, action_idx] = q_new
        return self.policy_net.train_step(state, target)

    def train_long_memory(self):
        if len(self.memory) == 0:
            return 0.0

        batch_size = self.config.batch_size
        mini_sample = (
            random.sample(self.memory, batch_size)
            if len(self.memory) > batch_size
            else list(self.memory)
        )

        states = np.array([m[0] for m in mini_sample], dtype=np.float32)
        actions = np.array([m[1] for m in mini_sample], dtype=np.float32)
        rewards = np.array([m[2] for m in mini_sample], dtype=np.float32)
        next_states = np.array([m[3] for m in mini_sample], dtype=np.float32)
        dones = np.array([m[4] for m in mini_sample], dtype=bool)

        targets = self.policy_net.predict(states).copy()
        next_q_values = self.target_net.predict(next_states)
        max_next_q = np.max(next_q_values, axis=1)

        action_indices = np.argmax(actions, axis=1)
        q_updates = np.where(dones, rewards, rewards + self.config.gamma * max_next_q)
        targets[np.arange(len(mini_sample)), action_indices] = q_updates

        loss = self.policy_net.train_step(states, targets)

        if self.n_games % self.config.target_sync_every == 0:
            self.target_net.copy_weights_from(self.policy_net)

        return loss

    @staticmethod
    def compute_accuracy_index(avg_loss, safe_progress_steps, total_steps):
        q_confidence = 100.0 / (1.0 + max(0.0, avg_loss))
        nav_accuracy = 100.0 * (safe_progress_steps / max(1, total_steps))
        return 0.5 * q_confidence + 0.5 * nav_accuracy
