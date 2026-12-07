# Learning with influence-ops-analytics

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone learning to study information operations is welcome to use them. Each question points to the code where the idea lives. The answer sketches are short and deliberately incomplete: try first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e ".[dev]"`, then run `python examples/demo.py`. Everything below uses the synthetic corpus from `infoops.synthetic.make_corpus()`: organic users plus a seeded coordinated campaign, with fictional narratives ("Country X", "Project Y"). Please read the "Responsible use" section of the README first. These methods can harm real people if they are used carelessly.

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. NLP and clustering

### 1.1 ● How would you find similar propaganda narratives in a large volume of posts? Explain text embeddings, clustering and how to choose the number of clusters.

*Look at:* `fit_narratives()` in [`src/infoops/narratives.py`](src/infoops/narratives.py) and `near_duplicates()` in [`text.py`](src/infoops/text.py).

<details><summary>Answer sketch</summary>

- **Two different questions:**
  - *Copies:* the same text with small edits ("copypasta"). Character n-gram TF-IDF with cosine similarity (`near_duplicates`) is robust to the small edits used to evade exact-match filters.
  - *Narratives:* the same claim in different words. This needs a topic model or semantic embeddings.
- **The representations:**
  - *TF-IDF + NMF* (what the repo uses). Fast, deterministic and interpretable: each narrative is a list of top terms an analyst can read. It is weak on paraphrase and across languages.
  - *Sentence embeddings* (multilingual transformer models). They map paraphrases and translations close together. Cluster them with k-means, HDBSCAN (which finds a variable number of clusters and leaves noise unassigned) or agglomerative clustering. Common pipelines reduce dimension first, for example with UMAP.
- **Choosing the number of clusters:**
  - No single right answer. Try several values and compare silhouette scores (for embeddings), topic coherence (for topic models) and reconstruction error (the elbow, for NMF).
  - Most important: *read* samples from each cluster. Over-split narratives that say the same thing; under-split ones that mix claims.
  - HDBSCAN avoids fixing k, but you still choose a minimum cluster size.
- **Over time.** `narrative_bursts()` flags hours when a narrative's volume jumps far above its recent median (a robust z-score). Coordinated pushes often show up as bursts.
</details>

### 1.2 ●● Choose k for the narratives and defend your choice

Run `fit_narratives()` for k = 3 to 12 on the synthetic corpus. For each k, record the NMF reconstruction error (refit `NMF` yourself, or extend the function) and read the top terms. Pick a k and write two sentences explaining why. Then embed the posts with a sentence-embedding model of your choice, cluster them with HDBSCAN, and compare the groupings.

---

## 2. Social network analysis

### 2.1 ● How do co-posting networks and synchrony analysis find potentially coordinated accounts? Which graph metrics would you compute?

*Look at:* `cosharing_network()` and `coordinated_communities()` in [`coordination.py`](src/infoops/coordination.py).

<details><summary>Answer sketch</summary>

- **The network.** Link two accounts when they share the *same item* (URL, hashtag, near-duplicate text, image) within a short window (`window_s`, for example 60 seconds). Organic users rarely post the same thing within seconds of each other *repeatedly*; scheduled or centrally run accounts do. This is the logic of CooRnet (Giglietto et al., 2020) and Pacheco et al. (2021).
- **Behaviour, not content.** The method measures *how* accounts act together, not *what* they say. That is fairer and harder to dispute.
- **Repetition filter.** `min_weight` keeps only pairs that co-acted several times, which removes one-off coincidences.
- **Metrics:**
  - edge weight (number of co-actions);
  - component or community size;
  - density (the share of possible pairs that are linked; near 1 for a tight operation);
  - weighted degree and strength (who is central);
  - clustering coefficient;
  - Louvain communities to split a large component run by several operators.
- **Account features as a second, independent signal:**
  - posting regularity (`gap_cv`: low means clockwork posting);
  - account age, follower ratios, handle patterns;
  - night-time activity relative to the claimed location.
</details>

### 2.2 ●● A live event is not a campaign

During a televised final, thousands of genuine users post the same hashtag within the same minute.

```python
import numpy as np, pandas as pd
from infoops import make_corpus, cosharing_network, coordinated_communities

posts, _ = make_corpus(seed=2)
posts["tag"] = posts.hashtags.str[0]
rng = np.random.default_rng(0)
t = pd.Timestamp("2026-03-02 20:00")
event = pd.DataFrame({"account": [f"user_{i}" for i in range(80)],
                      "created_at": [t + pd.Timedelta(seconds=int(s)) for s in rng.uniform(0, 120, 80)],
                      "tag": "#final"})
both = pd.concat([posts[["account", "created_at", "tag"]], event])
for mw in (1, 3):
    c = coordinated_communities(cosharing_network(both, "tag", window_s=60, min_weight=mw))
    print(mw, len(c), c["size"].tolist())
```

With `min_weight=1`, the 80 genuine fans form a "coordinated" group. With `min_weight=3`, only the seeded campaign of 30 accounts remains. Explain why repetition is the key filter. Then design an organic group that *would* still pass the filter, such as a fan club that live-posts every match, and say how you would tell it apart from a campaign.

---

## 3. Detection reliability

### 3.1 ● How do you tell coordinated inauthentic behaviour from genuine users discussing the same event? How do you limit false positives and express uncertainty?

*Look at:* `automation_score()` and `redflag_score()` in [`accounts.py`](src/infoops/accounts.py), and the demo results in the README.

<details><summary>Answer sketch</summary>

- **Coordination is not inauthenticity.** Activists, newsrooms, fan groups and marketing teams coordinate openly. *Inauthenticity* is about deception: fake identities, hidden sponsorship, or one operator running many personas.
- **Combine independent signals:**
  - *Repeated* synchrony across *many* items, not one event;
  - account signals: recently created accounts in bulk, auto-generated handles, default images, clockwork posting;
  - content: near-identical text across "unrelated" accounts;
  - infrastructure, where it is legitimately available: shared links to the same newly registered domains.

  Each signal alone has innocent explanations; the combination is what matters.
- **Limit false positives:**
  - thresholds set on known organic baselines (live events, hashtag campaigns by real movements);
  - `min_weight` and window choices tested with sensitivity analysis;
  - human review of every flagged group, with the evidence laid out;
  - report *groups*, not individuals.
- **Express uncertainty.** Use graded confidence ("consistent with coordination", "likely inauthentic") with the evidence listed. Report how results change with the parameters. Never present a score as proof.
- **A lesson from the demo.** The IsolationForest anomaly score put only 14 of the 30 campaign accounts in its top 30, while the transparent red-flag score found all 30. A large, homogeneous campaign is not "anomalous" to isolation-based methods because it forms its own dense cluster (*masking*). Unsupervised scores need validation on labelled data, such as platform takedown archives.
</details>

### 3.2 ●●● Make the campaign harder to find

Modify `make_corpus()` so the campaign accounts:

- randomise their posting times by ±10 minutes;
- paraphrase rather than copy;
- are older and have realistic follower counts.

Which detectors still work? What does this tell you about the arms race, and about the value of *several* independent signals?

---

## 4. Going further and ethics

- ●●● **Real data, ethically.** Platform transparency archives of state-linked operations (removed accounts, released for research) are the best labelled data. Validate the pipeline on one, report precision and recall, and describe the gaps.
- ●●● **Cross-language narratives.** Translate a few campaign posts and check whether TF-IDF still groups them, then whether multilingual embeddings do.
- ●●● **Ethics and law.** What personal data does this pipeline touch, and what does GDPR require? Who could misuse a "coordinated accounts" list, and how would you publish findings responsibly (aggregation, review, right of reply)?

## Further reading

The references in the [README](README.md#references): Pacheco et al. (2021) and Giglietto et al. (2020) on coordination networks, Cresci (2020) on why single-account bot detection falls short, plus the NATO StratCom COE and EEAS reports for policy context.
