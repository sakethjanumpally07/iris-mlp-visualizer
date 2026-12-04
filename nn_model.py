import numpy as np


class NeuralNetwork:
    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 8,
        output_size: int = 3,
        learning_rate: float = 0.04,
        epochs: int = 500,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * 0.01
        self.b2 = np.zeros((1, self.output_size))

        self.loss_history: list[float] = []
        self.accuracy_history: list[float] = []

    def relu(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)

    def relu_derivative(self, z: np.ndarray) -> np.ndarray:
        return np.where(z > 0, 1, 0)

    def softmax(self, z: np.ndarray) -> np.ndarray:
        exp_values = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.probs = self.softmax(self.z2)
        return self.probs

    def compute_loss(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        clipped = np.clip(probs, 1e-12, 1.0)
        return float(-np.mean(np.sum(y_true * np.log(clipped), axis=1)))

    def compute_accuracy(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        predictions = np.argmax(probs, axis=1)
        true_labels = np.argmax(y_true, axis=1)
        return float(np.mean(predictions == true_labels))

    def backward(self, X: np.ndarray, y: np.ndarray) -> None:
        m = X.shape[0]
        delta3 = self.probs - y
        dW2 = np.dot(self.a1.T, delta3) / m
        db2 = np.sum(delta3, axis=0, keepdims=True) / m

        delta2 = np.dot(delta3, self.W2.T) * self.relu_derivative(self.z1)
        dW1 = np.dot(X.T, delta2) / m
        db1 = np.sum(delta2, axis=0, keepdims=True) / m

        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        for _ in range(self.epochs):
            probs = self.forward(X)
            loss = self.compute_loss(y, probs)
            accuracy = self.compute_accuracy(y, probs)
            self.loss_history.append(loss)
            self.accuracy_history.append(accuracy)
            self.backward(X, y)

    @classmethod
    def from_artifact(cls, bundle: dict) -> "NeuralNetwork":
        net = cls(
            input_size=int(bundle.get("input_size", 4)),
            hidden_size=int(bundle.get("hidden_size", 8)),
            output_size=int(bundle.get("output_size", 3)),
            learning_rate=float(bundle.get("learning_rate", 0.04)),
            epochs=int(bundle.get("epochs", 500)),
        )
        net.W1 = np.asarray(bundle["W1"], dtype=float)
        net.b1 = np.asarray(bundle["b1"], dtype=float)
        net.W2 = np.asarray(bundle["W2"], dtype=float)
        net.b2 = np.asarray(bundle["b2"], dtype=float)
        net.loss_history = list(bundle.get("loss_history", []))
        net.accuracy_history = list(bundle.get("accuracy_history", []))
        return net