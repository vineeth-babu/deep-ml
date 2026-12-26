import numpy as np
import math
def sigmoid(z):
    return 1/(1+np.exp(-z))
def backprop(mse,labels,z,s,w,b, features):
    mz=2*(z-labels)/len(labels)
    zs=sigmoid(s)*(1-sigmoid(s))
    sw=features
    sb=1
    a = mz * zs
    dw = np.sum(a[:, np.newaxis] * features, axis=0)#converting (3,) to (3,1) for broadcasting
    db = np.sum(a)

    return dw, db
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    uw=initial_weights
    ub=initial_bias
    mse_values=[]
    for i in range(epochs):
        s=features@uw+ub
        z=sigmoid(s)
        mse=np.sum((z-labels)**2)/len(labels)
        mse_values.append(mse)
        sw, sb = backprop(mse, labels, z, s,uw, ub, features )
        uw=uw-learning_rate*sw
        ub=ub-learning_rate*sb
    return (
    np.round(uw, 4).tolist(),
    round(ub, 4),
    np.round(mse_values, 4).tolist()
    )
