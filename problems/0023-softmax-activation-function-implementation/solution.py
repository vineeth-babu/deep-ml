import math

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    m= max(scores)
    sum=0
    for num in scores:
        sum=sum+(math.exp(num-m))
    return list(math.exp(x-num)/sum for x in scores)