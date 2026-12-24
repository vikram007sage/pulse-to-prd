"""Rank source sentences by question relevance and centrality, then reduce repetition."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.hybrid_retriever import normalize_for_index

def summarize(query,hits):
    candidates = [(h.review_id,s.strip()) for h in hits
                  for s in re.split(r'(?<=[.!?])\s+',h.review_text)[:12] if s.strip()]
    records = [normalize_for_index(text) for _,text in candidates]+[normalize_for_index(query)]
    features = TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit_transform(records)
    affinity = (features @ features.T).toarray()
    graph = affinity[:-1,:-1]
    relevance = affinity[:-1,-1]
    rank = np.ones(len(candidates))/len(candidates)
    transition = graph/np.maximum(graph.sum(axis=1,keepdims=True),1e-9)
    for _ in range(20):
        rank = .15/len(rank)+.85*transition.T@rank
    scores = .7*relevance+.3*rank/max(rank)
    picked=[]
    for _ in range(min(len(hits),3)):
        i=int(np.argmax(scores))
        if scores[i]<0: break
        picked.append(candidates[i])
        scores -= .35*graph[i]
        for j,(rid,_) in enumerate(candidates):
            if rid==candidates[i][0]:scores[j]=-1
    return "\n".join(f"[{rid}] {s}" for rid,s in picked)
