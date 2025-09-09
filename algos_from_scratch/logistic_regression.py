import numpy as np

class LogisticRegression:
    """
    Logistic Regression (binary classification) implemented from scratch using NumPy.

    Math:
    - Hypothesis (sigmoid function):
        hθ(x) = 1 / (1 + exp(-θᵀx))

    - Loss (binary cross-entropy):
        J(θ) = -(1/m) * Σ [ yᵢ log(hθ(xᵢ)) + (1-yᵢ) log(1 - hθ(xᵢ)) ]

    - Gradient descent update:
        θ := θ - α * (1/m) * Xᵀ(hθ(X) - y)

    Args:
        lr (float): learning rate
        epochs (int): number of iterations

    Attributes:
        weights (np.ndarray): learned weight vector
        bias (float): learned bias term
    """

    def __init__(self, lr: float = 0.01, epochs: int = 1000):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = 0

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit logistic regression model using gradient descent.

        Args:
            X (np.ndarray): shape (m, n) feature matrix
            y (np.ndarray): shape (m,) labels (0 or 1)
        """
        m, n = X.shape
        self.weights = np.zeros(n)
        self.bias = 0

        for _ in range(self.epochs):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)

            # Gradients
            dw = (1 / m) * np.dot(X.T, (y_pred - y))
            db = (1 / m) * np.sum(y_pred - y)

            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability scores.
        """
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary class labels (0 or 1).
        """
        return (self.predict_proba(X) >= 0.5).astype(int)
