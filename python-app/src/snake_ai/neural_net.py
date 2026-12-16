import numpy as np


class ScratchNeuralNetwork:
    """
    Feed-forward Neural Network built completely from scratch using NumPy.
    Supports He initialization, ReLU activations, MSE loss, manual backpropagation,
    gradient clipping, Adam optimizer, and .npz checkpoint persistence.
    """

    def __init__(self, layer_sizes, learning_rate=0.001):
        self.layer_sizes = layer_sizes
        self.lr = learning_rate
        self.num_layers = len(layer_sizes) - 1

        self.weights = []
        self.biases = []

        self.m_w, self.v_w = [], []
        self.m_b, self.v_b = [], []
        self.t = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

        self._init_parameters()

    def _init_parameters(self):
        for i in range(self.num_layers):
            in_dim = self.layer_sizes[i]
            out_dim = self.layer_sizes[i + 1]

            scale = np.sqrt(2.0 / in_dim) if i < self.num_layers - 1 else np.sqrt(1.0 / in_dim)
            w = np.random.randn(in_dim, out_dim).astype(np.float32) * scale
            b = np.zeros((1, out_dim), dtype=np.float32)

            self.weights.append(w)
            self.biases.append(b)

            self.m_w.append(np.zeros_like(w))
            self.v_w.append(np.zeros_like(w))
            self.m_b.append(np.zeros_like(b))
            self.v_b.append(np.zeros_like(b))

    @staticmethod
    def _relu(z):
        return np.maximum(0.0, z)

    def forward(self, x, cache_activations=False):
        if x.ndim == 1:
            x = x.reshape(1, -1)

        a = x.astype(np.float32)
        caches = []

        for i in range(self.num_layers):
            z = a @ self.weights[i] + self.biases[i]
            if cache_activations:
                caches.append((a, z))

            if i < self.num_layers - 1:
                a = self._relu(z)
            else:
                a = z

        return (a, caches) if cache_activations else a

    def predict(self, x):
        return self.forward(x, cache_activations=False)

    def train_step(self, x, y_target):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if y_target.ndim == 1:
            y_target = y_target.reshape(1, -1)

        y_pred, caches = self.forward(x, cache_activations=True)
        batch_size, out_dim = y_pred.shape

        diff = y_pred - y_target
        loss = float(np.mean(diff ** 2))
        dz = (2.0 / (batch_size * out_dim)) * diff

        self.t += 1
        grads_w = [None] * self.num_layers
        grads_b = [None] * self.num_layers

        for i in reversed(range(self.num_layers)):
            a_prev, _ = caches[i]
            dw = a_prev.T @ dz
            db = np.sum(dz, axis=0, keepdims=True)

            grads_w[i] = np.clip(dw, -5.0, 5.0)
            grads_b[i] = np.clip(db, -5.0, 5.0)

            if i > 0:
                da_prev = dz @ self.weights[i].T
                _, z_prev = caches[i - 1]
                dz = da_prev * (z_prev > 0).astype(np.float32)

        bias_corr1 = 1.0 - (self.beta1 ** self.t)
        bias_corr2 = 1.0 - (self.beta2 ** self.t)

        for i in range(self.num_layers):
            self.m_w[i] = self.beta1 * self.m_w[i] + (1.0 - self.beta1) * grads_w[i]
            self.v_w[i] = self.beta2 * self.v_w[i] + (1.0 - self.beta2) * (grads_w[i] ** 2)
            m_hat_w = self.m_w[i] / bias_corr1
            v_hat_w = self.v_w[i] / bias_corr2
            self.weights[i] -= self.lr * m_hat_w / (np.sqrt(v_hat_w) + self.eps)

            self.m_b[i] = self.beta1 * self.m_b[i] + (1.0 - self.beta1) * grads_b[i]
            self.v_b[i] = self.beta2 * self.v_b[i] + (1.0 - self.beta2) * (grads_b[i] ** 2)
            m_hat_b = self.m_b[i] / bias_corr1
            v_hat_b = self.v_b[i] / bias_corr2
            self.biases[i] -= self.lr * m_hat_b / (np.sqrt(v_hat_b) + self.eps)

        return loss

    def copy_weights_from(self, other_net):
        for i in range(self.num_layers):
            self.weights[i] = other_net.weights[i].copy()
            self.biases[i] = other_net.biases[i].copy()

    def save(self, filepath):
        data = {}
        for i in range(self.num_layers):
            data[f"w_{i}"] = self.weights[i]
            data[f"b_{i}"] = self.biases[i]
        np.savez(filepath, **data)

    def load(self, filepath):
        loaded = np.load(filepath)
        for i in range(self.num_layers):
            self.weights[i] = loaded[f"w_{i}"]
            self.biases[i] = loaded[f"b_{i}"]
