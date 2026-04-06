import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via batch gradient descent.
    Returns (w, b).

    X: array of shape (n_samples, n_features)
    y: array of shape (n_samples,) with 0/1 labels
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    n_samples, n_features = X.shape

    # Initialize parameters
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    for _ in range(steps):
        # Linear logits: (n_samples,)
        z = X @ w + b

        # Predicted probabilities: (n_samples,)
        y_hat = _sigmoid(z)

        # Gradients of binary cross-entropy w.r.t w and b
        error = y_hat - y          # (n_samples,)
        dw = (X.T @ error) / n_samples   # (n_features,)
        db = np.sum(error) / n_samples   # scalar

        # Parameter update
        w -= lr * dw
        b -= lr * db

    return w, b