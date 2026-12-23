import numpy as np
import math

def pre(y_true, y_pred):
    if(np.sum(y_pred)==0):
        return 0
    return float(np.sum(y_true * y_pred)/np.sum(y_pred))

def rec(y_true, y_pred):
    if(np.sum(y_true)==0):
        return 0
    return float(np.sum(y_true * y_pred)/np.sum(y_true))


def f_score(y_true, y_pred, beta):
    """
    Calculate F-Score for a binary classification task.

    :param y_true: Numpy array of true labels
    :param y_pred: Numpy array of predicted labels
    :param beta: Weight of recall relative to precision (beta > 1 favours recall)
    :return: F-Score rounded to three decimal places
    """
    p= pre(y_true, y_pred)
    r= rec(y_true, y_pred)
    if beta**2*p+r==0:
        return 0.0
    
    return round(((1+beta**2)*p*r)/((beta**2*p)+r),3)
