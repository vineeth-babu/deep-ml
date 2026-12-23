
from collections import Counter

import numpy as np

def confusion_matrix(data):
    # Implement the function here
    TP=0
    FP=0
    FN=0
    TN=0
    for i in range(len(data)):
        if data[i]==[1,1]:
            TP+=1
        elif data[i]==[0,1]:
            FP+=1
        elif  data[i]==[1,0]:
            FN+=1
        else:
            TN+=1
        
    return [[TP,FN],[FP,TN]]
