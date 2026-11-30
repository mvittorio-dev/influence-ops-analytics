"""Narrative discovery (topic model) and emerging-narrative burst detection.

NMF on TF-IDF is fast, deterministic-ish and interpretable — good for analysts.
Swap in sentence embeddings + clustering for multilingual corpora.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import normalize


def fit_narratives(texts, n_narratives=8, top_terms=8, random_state=0, max_features=5000,
                   stop_words="english"):
    """Return (assignments array, narratives DataFrame[narrative, top_terms, share])."""
    vec = TfidfVectorizer(max_features=max_features, stop_words=stop_words, ngram_range=(1, 2),
                          min_df=2, max_df=0.5)
    X = vec.fit_transform([normalize(t) for t in texts])
    nmf = NMF(n_components=n_narratives, init="nndsvda", random_state=random_state, max_iter=400)
    W = nmf.fit_transform(X)
    assign = W.argmax(1)
    vocab = np.array(vec.get_feature_names_out())
    rows = [{"narrative": k, "top_terms": ", ".join(vocab[np.argsort(-nmf.components_[k])[:top_terms]]),
             "share": float((assign == k).mean())} for k in range(n_narratives)]
    return assign, pd.DataFrame(rows).set_index("narrative")


def narrative_bursts(df, time_col="created_at", narrative_col="narrative", freq="h", window=24, z=4.0):
    """Flag periods where a narrative's volume exceeds its trailing mean by ``z`` robust SDs."""
    counts = (df.set_index(time_col).groupby(narrative_col).resample(freq).size()
              .unstack(0).fillna(0))
    med = counts.rolling(window, min_periods=3).median().shift(1)
    mad = (counts - med).abs().rolling(window, min_periods=3).median().shift(1) * 1.4826 + 1
    zscore = (counts - med) / mad
    return zscore.stack().rename("z").reset_index().query("z >= @z")
