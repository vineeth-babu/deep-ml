import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    m=np.max(scores)
    exps=np.exp(scores-m)
    return np.log(exps/np.sum(exps))