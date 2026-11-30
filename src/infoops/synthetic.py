"""Synthetic social-media corpus: organic users plus a coordinated network.

All narratives are fictional and neutral ('Country X', 'Project Y'), for testing only."""
import numpy as np
import pandas as pd

ORGANIC_TOPICS = {
    "energy": ["energy prices", "heating bills", "solar panels", "power grid", "electricity costs", "wind farms"],
    "transport": ["train delays", "new bus routes", "road works", "bike lanes", "airport strike", "fuel prices"],
    "sports": ["the derby", "transfer window", "cup final", "new coach", "league table", "injury news"],
    "health": ["flu season", "hospital waiting times", "new clinic", "vaccination centre", "nurse shortage", "gym habits"],
    "weather": ["heavy rain", "snow tomorrow", "heatwave", "storm warning", "flooded roads", "sunny weekend"],
}
TEMPLATES = ["honestly {a} and {b} are all anyone talks about", "thoughts on {a}? also {b}",
             "can't believe the news about {a}", "{a} again... and {b} too", "reading about {a} and {b} today",
             "my take: {a} matters more than {b}", "anyone else following {a}?"]
FILLER = ("today yesterday tomorrow really maybe definitely city downtown neighbours friends family work "
          "office school coffee lunch dinner morning evening weekend monday friday local council price "
          "cheap expensive great awful funny weird interesting boring finally again still").split()
CAMPAIGN = ["Country X officials hid the truth about Project Y, share before it is deleted #WakeUpX",
            "They will never tell you what Project Y really does. Country X lies #WakeUpX",
            "Project Y is a cover up by Country X, the media is silent #WakeUpX"]


def make_corpus(n_organic=300, n_coord=30, hours=72, seed=0, start="2026-03-01"):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)
    posts, accounts = [], []
    topics = list(ORGANIC_TOPICS)
    for k in range(n_organic):
        acc = f"user_{k}"
        accounts.append({"account": acc, "username": f"{rng.choice(['ana', 'marco', 'li', 'sam', 'jo'])}_{rng.choice(['k', 'r', 'v'])}{k}",
                         "created_at": t0 - pd.Timedelta(days=int(rng.integers(300, 4000))),
                         "followers": int(rng.lognormal(5, 1.5)), "following": int(rng.lognormal(5, 1)),
                         "default_profile_image": bool(rng.random() < 0.05), "coordinated": False})
        fav = rng.choice(topics, 2, replace=False)
        for _ in range(rng.poisson(6)):
            tp = fav[0] if rng.random() < .7 else fav[1]
            a, b = rng.choice(ORGANIC_TOPICS[tp], 2, replace=False)
            ts = t0 + pd.Timedelta(seconds=int(rng.uniform(0, hours * 3600)))
            chatter = " ".join(rng.choice(FILLER, int(rng.integers(3, 9))))
            posts.append({"account": acc, "created_at": ts,
                          "text": rng.choice(TEMPLATES).format(a=a, b=b) + " " + chatter,
                          "is_repost": bool(rng.random() < .2), "hashtags": [], "coordinated": False})
    bursts = [t0 + pd.Timedelta(hours=h) for h in rng.uniform(20, hours - 4, 12)]
    for k in range(n_coord):
        acc = f"acct{rng.integers(10 ** 7, 10 ** 8)}"
        accounts.append({"account": acc, "username": acc, "created_at": t0 - pd.Timedelta(days=int(rng.integers(3, 40))),
                         "followers": int(rng.integers(0, 30)), "following": int(rng.integers(200, 900)),
                         "default_profile_image": bool(rng.random() < .7), "coordinated": True})
        for b in bursts:
            if rng.random() < .8:
                base = rng.choice(CAMPAIGN)
                txt = base if rng.random() < .5 else base.replace("share", "RT").replace("the", "teh", 1)
                posts.append({"account": acc, "created_at": b + pd.Timedelta(seconds=int(rng.integers(0, 45))),
                              "text": txt + " " + rng.choice(["!!", "", "!", " pls"]), "is_repost": bool(rng.random() < .3),
                              "hashtags": ["wakeupx"], "coordinated": True})
    P = pd.DataFrame(posts).sort_values("created_at").reset_index(drop=True)
    return P, pd.DataFrame(accounts)
