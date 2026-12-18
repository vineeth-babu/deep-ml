import numpy as np
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_logistic(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    Implements binary classification prediction using Logistic Regression.

    Args:
        X: Input feature matrix (shape: N x D)
        weights: Model weights (shape: D)
        bias: Model bias

    Returns:
        Binary predictions (0 or 1)
    
    """
    pred= sigmoid(X @ weights +bias)

    pred = pred.tolist()

    return list(1 if x>=0.5 else 0 for x in pred )
    # return pred
    