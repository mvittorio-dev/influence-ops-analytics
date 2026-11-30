"""Text normalisation and near-duplicate ('copypasta') detection."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

_URL = re.compile(r"https?://\S+"); _MENTION = re.compile(r"@\w+"); _WS = re.compile(r"\s+")


def normalize(text):
    t = _URL.sub(" url ", str(text).lower())
    t = _MENTION.sub(" @user ", t)
    return _WS.sub(" ", re.sub(r"[^\w#@ ]", " ", t)).strip()


def near_duplicates(texts, threshold=0.8, ngram=(3, 5)):
    """Pairs of posts whose character n-gram TF-IDF cosine similarity ≥ ``threshold``.
    Character n-grams are robust to the small edits used to evade exact-match filters.
    Returns DataFrame[i, j, similarity]."""
    norm = [normalize(t) for t in texts]
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=1, sublinear_tf=True).fit_transform(norm)
    nn = NearestNeighbors(radius=1 - threshold, metric="cosine").fit(X)
    dist, idx = nn.radius_neighbors(X, sort_results=True)
    rows = [(i, j, 1 - d) for i, (ds, js) in enumerate(zip(dist, idx)) for d, j in zip(ds, js) if j > i]
    return pd.DataFrame(rows, columns=["i", "j", "similarity"])
