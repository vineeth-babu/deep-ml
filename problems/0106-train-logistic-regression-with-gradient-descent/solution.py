import numpy as np
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    # Your code here
    m, n = X.shape

    theta = np.zeros(n + 1)
    X = np.insert(X, 0, 1, axis=1)

    losses = []

    for k in range(iterations):
        # Prediction
        y_pred = sigmoid(X @ theta)

        # Calculate and record loss BEFORE updating
        loss = -np.sum(
            y * np.log(y_pred) +
            (1-y) * np.log(1-y_pred)
        )
        losses.append(round(float(loss), 4))

        # Calculate gradient
        err = y_pred - y
        gradient = X.T @ err

        # Update parameters
        theta = theta - learning_rate * gradient

    return np.round(theta, 4).tolist(), losses
