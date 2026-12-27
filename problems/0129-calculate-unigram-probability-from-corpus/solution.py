def unigram_probability(corpus: str, word: str) -> float:
    corpus=list(corpus.split())
    from collections import Counter
    u=Counter(corpus)
    return u[word]/len(corpus)