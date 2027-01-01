import numpy as np
def softmax(L):
    L=L-np.max(L, axis=1, keepdims=True)
    exps=np.exp(L)
    return exps/np.sum(exps,axis=1,keepdims=True)



def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def masked_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Compute masked self-attention.
    """
    # Your code here
    A=Q@np.transpose(K)/np.sqrt(len(Q[0]))
    A=softmax(A+mask)
    return A@V