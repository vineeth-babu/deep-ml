def unigram_probability(corpus: str, word: str) -> float:
    corpus=list(corpus.split())
    u={}
    for token in corpus:
        u[token]=u.get(token,0)+1
    
    return u[word]/len(corpus)