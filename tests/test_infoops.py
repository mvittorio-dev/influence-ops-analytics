import numpy as np
import pandas as pd
from infoops import (account_features, automation_score, coordinated_communities, cosharing_network,
                     fit_narratives, make_corpus, near_duplicates, normalize, parse_x_v2,
                    redflag_score)


def test_normalize():
    assert normalize("Hello @bob see https://x.co/a!!") == "hello @user see url"


def test_near_duplicates_robust_to_edits():
    p = near_duplicates(["Project Y is a cover up by Country X #wakeupx",
                         "Project Y is a cover-up by Country X!! #WakeUpX", "I like trains"], threshold=0.7)
    assert list(zip(p.i, p.j)) == [(0, 1)]


def test_coordination_network_finds_campaign():
    P, A = make_corpus(80, 15, seed=1)
    G = cosharing_network(P.assign(item=P.hashtags.str[0]), "item", window_s=60, min_weight=3)
    c = coordinated_communities(G)
    members = set(c.members.iloc[0]); truth = set(A.account[A.coordinated])
    assert len(members & truth) / len(members) > 0.9 and len(members & truth) / len(truth) > 0.8


def test_narratives_and_scores():
    P, A = make_corpus(100, 15, seed=3)
    assign, narr = fit_narratives(P.text, 5)
    assert len(assign) == len(P) and abs(narr.share.sum() - 1) < 1e-9
    f = account_features(P, A)
    truth = set(A.account[A.coordinated])
    assert len(set(redflag_score(f).head(15).index) & truth) >= 13
    assert len(automation_score(f)) == len(f)


def test_parse_x_v2():
    page = {"data": [{"id": "1", "author_id": "u1", "created_at": "2026-01-01T10:00:00Z", "text": "hi #Tag",
                      "entities": {"hashtags": [{"tag": "Tag"}]},
                      "referenced_tweets": [{"type": "retweeted", "id": "0"}]}],
            "includes": {"users": [{"id": "u1", "username": "abc123", "created_at": "2025-12-01T00:00:00Z",
                                    "public_metrics": {"followers_count": 5, "following_count": 500},
                                    "profile_image_url": "https://x/default_profile_normal.png"}]}}
    P, A = parse_x_v2([page])
    assert P.is_repost[0] and P.hashtags[0] == ["tag"] and A.default_profile_image[0]
