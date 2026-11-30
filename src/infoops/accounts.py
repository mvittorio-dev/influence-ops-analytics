"""Account-level behavioural features and an unsupervised automation/inauthenticity score."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


def _digit_share(s):
    s = str(s)
    return sum(ch.isdigit() for ch in s) / max(len(s), 1)


def account_features(posts, accounts, now=None):
    """posts: account, created_at, is_repost; accounts: account, created_at, followers, following,
    username, default_profile_image (bool). Returns one row per account."""
    now = pd.Timestamp(now) if now is not None else posts["created_at"].max()
    g = posts.groupby("account")
    span_days = ((g["created_at"].max() - g["created_at"].min()).dt.total_seconds() / 86400).clip(lower=1)
    gaps = g["created_at"].apply(lambda s: s.sort_values().diff().dt.total_seconds().dropna())
    f = pd.DataFrame({
        "posts_per_day": g.size() / span_days,
        "repost_share": g["is_repost"].mean(),
        "median_gap_s": gaps.groupby(level=0).median(),
        "gap_cv": gaps.groupby(level=0).std() / gaps.groupby(level=0).mean(),   # low = clockwork posting
        "night_share": g["created_at"].apply(lambda s: s.dt.hour.isin(range(0, 6)).mean()),
    })
    a = accounts.set_index("account")
    f = f.join(pd.DataFrame({
        "account_age_days": (now - pd.to_datetime(a["created_at"])).dt.days,
        "log_followers": np.log1p(a["followers"]),
        "follow_ratio": np.log1p(a["following"]) - np.log1p(a["followers"]),
        "username_digit_share": a["username"].map(_digit_share),
        "default_image": a["default_profile_image"].astype(int),
    }), how="left")
    return f.fillna(f.median(numeric_only=True))


def automation_score(features, contamination=0.1, random_state=0):
    """IsolationForest anomaly score on behavioural features (higher = more unusual).
    Use for triage; validate against known datasets (e.g. Botometer/TwiBot benchmarks)."""
    X = RobustScaler().fit_transform(features)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state).fit(X)
    return pd.Series(-iso.score_samples(X), index=features.index, name="automation_score").sort_values(ascending=False)


RED_FLAGS = {
    "account_age_days": lambda x: x < 90,           # recently created
    "follow_ratio": lambda x: x > 2.0,              # follows ≫ followers (log scale)
    "username_digit_share": lambda x: x > 0.3,      # auto-generated handles
    "default_image": lambda x: x == 1,
    "log_followers": lambda x: x < np.log1p(50),
}


def redflag_score(features, flags=RED_FLAGS):
    """Transparent, rule-based score: share of red flags raised (0–1). Easier to explain
    than an anomaly score, and immune to the 'masking' that hurts IsolationForest when
    a campaign is a large, homogeneous cluster of accounts."""
    hits = pd.DataFrame({k: f(features[k]) for k, f in flags.items() if k in features})
    return hits.mean(1).rename("redflag_score").sort_values(ascending=False)
