# influence-ops-analytics

Finds coordinated inauthentic behaviour and recurring narratives in social-media data, with a module for the X/Twitter API v2. The detectors look at how content spreads (timing, shared links, copy-pasted text), not at whether it is true.

![CI](https://github.com/mvittorio-dev/influence-ops-analytics/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/influence_ops.png)

## Background

State and non-state influence operations use networks of accounts to make fringe narratives look popular. They post near-identical text, push the same links and hashtags within seconds of each other, and run fresh or automated accounts. NATO StratCom COE, the EU's EEAS (FIMI reports), platform trust-and-safety teams, newsrooms and researchers all need transparent, reproducible detection. Detection that relies on judging content is slow and contested. Looking at coordination instead is quicker and easier to defend.

## Pipeline

| Step | Function | Signal |
|---|---|---|
| 1. Copypasta | `near_duplicates` | Character n-gram TF-IDF cosine, robust to small edits, typos and emoji padding |
| 2. Narratives | `fit_narratives`, `narrative_bursts` | NMF topics with interpretable top terms; robust z-score bursts per narrative |
| 3. Coordination | `cosharing_network`, `coordinated_communities` | Accounts sharing the same item (URL, hashtag, text cluster) within *Δt* seconds, repeatedly (CooRnet logic) |
| 4. Accounts | `account_features`, `redflag_score`, `automation_score` | Account age, follow ratio, handle entropy, default image, posting regularity, night share |
| X / Twitter | `parse_x_v2` | Flattens API v2 search responses (tweets + users + referenced tweets) into `posts` and `accounts` tables |

## Demo results (synthetic corpus, 30 seeded campaign accounts among 300 organic users)

```
Near-duplicate clusters with ≥10 posts: 4 covering 298 posts (precision 0.97)
Largest coordinated community: 30 accounts; precision 1.00, recall 1.00
IsolationForest score: 14/30 campaign accounts in the top 30
Red-flag score:        30/30 campaign accounts in the top 30
```

The anomaly detector does worse than simple, explainable red flags here. A large, homogeneous campaign *masks* itself from isolation-based methods. Knowing this limitation matters.

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
```

```python
from infoops import parse_x_v2, cosharing_network, coordinated_communities
posts, accounts = parse_x_v2(api_pages)
posts["tag"] = posts.hashtags.str[0]
G = cosharing_network(posts, "tag", window_s=60, min_weight=3)
coordinated_communities(G)
```

## Data sources

- **X API v2** (paid tiers) or research-access programmes. Under the EU Digital Services Act Art. 40, vetted researchers can request platform data.
- **Meta Content Library**, Telegram public channels (e.g. via Telethon), Bluesky firehose (open)
- Reference datasets: X/Twitter Transparency Center state-linked operations archives, TwiBot-22, and EUvsDisinfo for labelled narratives

## Responsible use

- Coordination is not proof of inauthenticity. Activists, fan groups and newsrooms also coordinate. Every flagged group needs human review and context.
- Work with aggregated results. Do not publish personal data, and follow platform terms and data-protection law (GDPR and others).
- The synthetic narratives are fictional ("Country X", "Project Y") and exist only for testing.

## Learning with this repo

If you are studying information operations, this repo doubles as a course module: narrative clustering, co-sharing networks, and the hard part, avoiding false accusations. The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## References

- Pacheco, D., Hui, P.-M., Torres-Lugo, C., Truong, B. T., Flammini, A., & Menczer, F. (2021). Uncovering coordinated networks on social media: Methods and case studies. In *Proceedings of the International AAAI Conference on Web and Social Media (ICWSM)*, 15, 455–466. https://doi.org/10.1609/icwsm.v15i1.18075
  The general co-behaviour network method implemented in `coordination.py` (shared hashtags, URLs, images or timing).
- Giglietto, F., Righetti, N., Rossi, L., & Marino, G. (2020). It takes a village to manipulate the media: Coordinated link sharing behavior during 2018 and 2019 Italian elections. *Information, Communication & Society*, 23(6), 867–891. https://doi.org/10.1080/1369118X.2020.1739732
  Coordinated link-sharing detection; the URL co-sharing case of `cosharing_network`.
- Cresci, S. (2020). A decade of social bot detection. *Communications of the ACM*, 63(10), 72–83. https://doi.org/10.1145/3409116
  Background: explains why single-account bot detection falls short and group-based coordination detection, the approach here, is needed.
- Fredheim, R. (2023). *Virtual Manipulation Brief 2023/1: Generative AI and its implications for social media analysis*. NATO Strategic Communications Centre of Excellence.
  Policy context: NATO StratCom COE monitoring of automated Russian-language messaging about NATO.
- European External Action Service (2024, January). *2nd EEAS Report on Foreign Information Manipulation and Interference Threats: A Framework for Networked Defence*.
  Policy context: the EU's FIMI framework and threat landscape that this kind of analysis supports.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Maintained by Michele Vittorio.
