import numpy as np

def compute_cross_entropy_loss(predicted_probs: np.ndarray, true_labels: np.ndarray, epsilon = 1e-15) -> float:
    predicted_probs=np.clip(predicted_probs, epsilon, 1-epsilon)
    predicted_probs=np.log(predicted_probs)
    loss= -true_labels * predicted_probs
    sample_loss=np.sum(loss, axis=1)
    return np.mean(sample_loss)
   