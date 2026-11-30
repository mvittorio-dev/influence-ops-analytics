"""Coordinated link/hashtag/text sharing networks.

Two accounts are linked when they post the same item (URL, hashtag, or a
near-duplicate text cluster) within ``window_s`` seconds of each other.
Edge weights count such co-actions; only pairs that coordinate repeatedly
(``min_weight``) are kept. This is the logic of CooRnet (Giglietto et al., 2020)
and Pacheco et al. (2021), and it does not depend on content judgements —
it measures *behaviour*.
"""
import itertools

import networkx as nx
import numpy as np
import pandas as pd


def cosharing_network(df, item_col, account_col="account", time_col="created_at", window_s=60, min_weight=3):
    d = df[[account_col, item_col, time_col]].dropna().sort_values(time_col)
    t = d[time_col].astype("int64") // 10 ** 9
    d = d.assign(_t=t.to_numpy())
    w = {}
    for _, g in d.groupby(item_col):
        if g[account_col].nunique() < 2:
            continue
        acc = g[account_col].to_numpy(); ts = g["_t"].to_numpy()
        j0 = 0
        for i in range(len(g)):
            while ts[i] - ts[j0] > window_s:
                j0 += 1
            for j in range(j0, i):
                if acc[i] != acc[j]:
                    e = tuple(sorted((acc[i], acc[j])))
                    w[e] = w.get(e, 0) + 1
    G = nx.Graph()
    G.add_weighted_edges_from((a, b, c) for (a, b), c in w.items() if c >= min_weight)
    return G


def coordinated_communities(G, min_size=3, method="components", seed=0):
    """Groups of coordinating accounts with size, density and total weight.

    ``method="components"`` (default) — connected components; appropriate because edges
    already require *repeated* co-action. ``"louvain"`` splits large components into
    denser sub-groups (useful for big networks with several operators)."""
    if G.number_of_edges() == 0:
        return pd.DataFrame(columns=["community", "size", "density", "weight", "members"])
    comms = (nx.community.louvain_communities(G, weight="weight", seed=seed) if method == "louvain"
             else list(nx.connected_components(G)))
    rows = []
    for k, c in enumerate(sorted(comms, key=len, reverse=True)):
        if len(c) < min_size:
            continue
        H = G.subgraph(c)
        rows.append({"community": k, "size": len(c), "density": nx.density(H),
                     "weight": H.size(weight="weight"), "members": sorted(c)})
    return pd.DataFrame(rows)
