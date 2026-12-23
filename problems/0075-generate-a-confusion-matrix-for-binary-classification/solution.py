
from collections import Counter

import numpy as np

# import numpy as np

def confusion_matrix(data):
    data = np.array(data)

    TP = np.sum(np.all(data == [1, 1], axis=1))
    FP = np.sum(np.all(data == [0, 1], axis=1))
    FN = np.sum(np.all(data == [1, 0], axis=1))
    TN = np.sum(np.all(data == [0, 0], axis=1))

    return [[TP, FN], [FP, TN]]