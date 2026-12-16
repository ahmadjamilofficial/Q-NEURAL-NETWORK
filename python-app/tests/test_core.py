import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from snake_ai.agent import DQNAgent
from snake_ai.config import AppConfig
from snake_ai.neural_net import ScratchNeuralNetwork


class TestScratchNeuralNetwork(unittest.TestCase):
    def test_forward_shape(self):
        net = ScratchNeuralNetwork([11, 128, 64, 3])
        x = np.random.randn(8, 11).astype(np.float32)
        out = net.predict(x)
        self.assertEqual(out.shape, (8, 3))

    def test_backprop_reduces_loss(self):
        np.random.seed(42)
        net = ScratchNeuralNetwork([11, 32, 3], learning_rate=0.01)
        x = np.ones((4, 11), dtype=np.float32)
        target = np.array([[10.0, -5.0, 0.0]] * 4, dtype=np.float32)

        initial_loss = net.train_step(x, target)
        for _ in range(60):
            final_loss = net.train_step(x, target)
        self.assertLess(final_loss, initial_loss * 0.25)

    def test_save_and_load_roundtrip(self):
        net1 = ScratchNeuralNetwork([11, 16, 3])
        net2 = ScratchNeuralNetwork([11, 16, 3])
        x = np.random.randn(2, 11).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "test_model.npz"
            net1.save(ckpt)
            net2.load(ckpt)
            np.testing.assert_allclose(net1.predict(x), net2.predict(x), rtol=1e-5)


class TestDQNAgent(unittest.TestCase):
    def test_action_is_valid_one_hot(self):
        agent = DQNAgent(AppConfig(total_episodes=100))
        state = np.zeros(11, dtype=np.float32)
        action = agent.get_action(state, eval_mode=True)
        self.assertEqual(len(action), 3)
        self.assertEqual(sum(action), 1)

    def test_accuracy_index_bounds(self):
        acc = DQNAgent.compute_accuracy_index(avg_loss=0.25, safe_progress_steps=40, total_steps=50)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 100.0)


if __name__ == "__main__":
    unittest.main()
