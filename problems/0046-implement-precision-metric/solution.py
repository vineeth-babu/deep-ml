import numpy as np
def precision(y_true, y_pred):
    # Your code here
    if np.sum(y_pred)==0:
        return 0.0
    
    return (np.sum(y_pred * y_true)/np.sum(y_pred))
