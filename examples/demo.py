"""Demo: find a coordinated influence campaign hidden in organic posts.

1. near-duplicate (copypasta) detection   2. narrative discovery
3. co-sharing coordination network         4. account behaviour scoring

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from infoops import (account_features, automation_score, coordinated_communities, cosharing_network,
                     fit_narratives, make_corpus, near_duplicates, redflag_score)

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

posts, accounts = make_corpus(n_organic=120 if args.quick else 300, n_coord=20 if args.quick else 30, seed=2)
print(f"{len(posts)} posts from {posts.account.nunique()} accounts")

pairs = near_duplicates(posts.text, threshold=0.75)
n = len(posts)
adj = coo_matrix((np.ones(len(pairs)), (pairs.i, pairs.j)), shape=(n, n))
_, posts["dup_cluster"] = connected_components(adj, directed=False)
sizes = posts.dup_cluster.map(posts.dup_cluster.value_counts())
posts["copypasta"] = sizes >= 10
print(f"Near-duplicate clusters with ≥10 posts: {posts.loc[posts.copypasta, 'dup_cluster'].nunique()} "
      f"covering {posts.copypasta.sum()} posts (precision {posts.loc[posts.copypasta, 'coordinated'].mean():.2f})")

assign, narr = fit_narratives(posts.text, n_narratives=6)
posts["narrative"] = assign
print(narr.round(2).to_string())

G = cosharing_network(posts[posts.copypasta], "dup_cluster", window_s=60, min_weight=3)
comms = coordinated_communities(G)
truth = set(accounts.loc[accounts.coordinated, "account"])
if len(comms):
    found = set(comms.members.iloc[0])
    print(f"Largest coordinated community: {len(found)} accounts; precision {len(found & truth) / len(found):.2f}, "
          f"recall {len(found & truth) / len(truth):.2f}")

feats = account_features(posts, accounts)
score = automation_score(feats)
top = score.head(len(truth)).index
print(f"IsolationForest score: {len(set(top) & truth)}/{len(truth)} campaign accounts in the top {len(truth)}")
rf = redflag_score(feats)
print(f"Red-flag score:        {len(set(rf.head(len(truth)).index) & truth)}/{len(truth)} campaign accounts in the top {len(truth)}")

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
pos = nx.spring_layout(G, seed=1, weight="weight")
nx.draw_networkx(G, pos, ax=ax[0], node_size=40, with_labels=False, width=.3,
                 node_color=["tab:red" if v in truth else "tab:blue" for v in G.nodes])
ax[0].set_title("Co-posting network (red = seeded campaign)"); ax[0].axis("off")
vol = posts.set_index("created_at").groupby("narrative").resample("2h").size().unstack(0).fillna(0)
vol.plot(ax=ax[1], lw=1); ax[1].set_title("Narrative volume (2-hour bins) — bursts reveal coordination")
fig.tight_layout(); fig.savefig(out / "influence_ops.png", dpi=120)
print("saved", out / "influence_ops.png")
