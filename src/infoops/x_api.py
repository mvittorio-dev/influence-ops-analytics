"""Parser for X (Twitter) API v2 responses and academic/archival exports.

Accepts the JSON returned by /2/tweets/search/* with
``expansions=author_id,referenced_tweets.id`` and
``user.fields=created_at,public_metrics,profile_image_url,username``.
Produces the ``posts`` and ``accounts`` tables used by the rest of the package.
Respect X's Developer Agreement and applicable law; share derived, aggregated results.
"""
import pandas as pd


def parse_x_v2(pages):
    """pages: list of API response dicts (one per paginated call). Returns (posts, accounts)."""
    posts, users = [], {}
    for page in pages:
        for u in page.get("includes", {}).get("users", []):
            pm = u.get("public_metrics", {})
            users[u["id"]] = {"account": u["id"], "username": u.get("username", ""),
                              "created_at": u.get("created_at"), "followers": pm.get("followers_count", 0),
                              "following": pm.get("following_count", 0),
                              "default_profile_image": "default_profile" in u.get("profile_image_url", "")}
        for t in page.get("data", []):
            refs = {r["type"]: r["id"] for r in t.get("referenced_tweets", [])}
            ent = t.get("entities", {})
            posts.append({"post_id": t["id"], "account": t["author_id"], "created_at": t.get("created_at"),
                          "text": t.get("text", ""), "is_repost": "retweeted" in refs,
                          "reposted_id": refs.get("retweeted"), "quoted_id": refs.get("quoted"),
                          "hashtags": [h["tag"].lower() for h in ent.get("hashtags", [])],
                          "urls": [u.get("expanded_url") for u in ent.get("urls", [])]})
    P = pd.DataFrame(posts)
    if len(P):
        P["created_at"] = pd.to_datetime(P["created_at"], utc=True).dt.tz_localize(None)
    A = pd.DataFrame(users.values())
    if len(A):
        A["created_at"] = pd.to_datetime(A["created_at"], utc=True).dt.tz_localize(None)
    return P, A
