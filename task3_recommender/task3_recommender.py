"""Task 3 - Content-based recommendation system (Netflix). Run from project root after Task 1."""
import re, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

OUT = "task3_recommender/"
RNG = np.random.default_rng(42)
df = pd.read_csv("data/netflix_clean.csv").reset_index(drop=True)
df["genre_set"] = df.genres.str.split("|").apply(set)

# Step 1: relevant content features
def tok(s): return re.sub(r"[^a-z0-9 ]", "", s.lower()).replace(" ", "_")   # 'Dramas' stays one token, names stay one token
def soup(r, use_genre=True):
    parts = [r.type.replace(" ", "_").lower(), "rating_" + tok(r.rating), "group_" + str(r.rating_group).lower()]
    if r.country != "Unknown": parts.append("country_" + tok(r.country))
    if r.director != "Unknown": parts += ["dir_" + tok(d) for d in r.director.split(", ")]
    if use_genre: parts += ["genre_" + tok(g) for g in r.genre_set] * 3        # genres weighted x3
    return " ".join(parts)

# Step 2: text preprocessing (tokenisation, lowercase, punctuation removal, TF-IDF weighting)
df["soup_full"] = df.apply(soup, axis=1)
df["soup_nogenre"] = df.apply(lambda r: soup(r, use_genre=False), axis=1)

def build(col):
    vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True)
    return vec.fit_transform(df[col])
X_full, X_nog = build("soup_full"), build("soup_nogenre")
print("TF-IDF matrix:", X_full.shape)

# Step 3: similarity (cosine on L2-normalised TF-IDF == linear kernel)
title_idx = pd.Series(df.index, index=df.title.str.lower()).groupby(level=0).first()

def recommend(title, k=10, X=X_full, same_type=False):
    i = title_idx.get(title.lower())
    if i is None:
        close = df.title[df.title.str.lower().str.contains(re.escape(title.lower()))].head(5).tolist()
        raise KeyError(f"'{title}' not found. Did you mean: {close}")
    sims = linear_kernel(X[i], X).ravel(); sims[i] = -1
    if same_type: sims[df.type != df.type[i]] = -1
    top = np.argsort(-sims)[:k]
    out = df.loc[top, ["title", "type", "country", "rating", "listed_in"]].copy()
    out.insert(1, "similarity", sims[top].round(3)); return out

# Step 4: recommendations for selected titles
demo = ["Ganglands", "Midnight Mass", "The Great British Baking Show", "Sankofa", "Motu Patlu in Wonderland"]
lines = []
for t in demo:
    if t.lower() not in title_idx: continue
    q = df.loc[title_idx[t.lower()]]
    lines.append(f"\n=== Because you watched: {t}  [{q.type} | {q.country} | {q.rating} | {q.listed_in}] ===")
    lines.append(recommend(t, 8).to_string(index=False))
open(OUT + "sample_recommendations.txt", "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines))

# Step 5: evaluate quality
# Relevance = Jaccard overlap of genres between query and recommendation (also: share of recs with >=1 shared genre,
# same-type rate). Compared against a random baseline and a model built WITHOUT genre information (so the genre
# metric is not circular).
K, N = 10, 1500
qs = RNG.choice(len(df), N, replace=False)
gs = df.genre_set.values; types = df.type.values

def evaluate(X=None, random=False):
    jac, hit, same = [], [], []
    for i in qs:
        if random: top = RNG.choice(np.delete(np.arange(len(df)), i), K, replace=False)
        else:
            s = linear_kernel(X[i], X).ravel(); s[i] = -1; top = np.argpartition(-s, K)[:K]
        j = [len(gs[i] & gs[t]) / len(gs[i] | gs[t]) for t in top]
        jac.append(np.mean(j)); hit.append(np.mean([x > 0 for x in j])); same.append(np.mean(types[top] == types[i]))
    return dict(mean_genre_jaccard=np.mean(jac), precision_at_10_shared_genre=np.mean(hit), same_type_rate=np.mean(same))

res = pd.DataFrame({"Random baseline": evaluate(random=True),
                    "Content model (no genres)": evaluate(X_nog),
                    "Content model (full features)": evaluate(X_full)}).T.round(3)
res["coverage"] = [np.nan, np.nan, np.nan]
cov = {}
for name, X in [("Content model (no genres)", X_nog), ("Content model (full features)", X_full)]:
    seen = set()
    for i in qs[:500]:
        s = linear_kernel(X[i], X).ravel(); s[i] = -1; seen.update(np.argpartition(-s, K)[:K].tolist())
    cov[name] = len(seen) / len(df)
res["coverage"] = res.index.map(lambda n: round(cov.get(n, np.nan), 3))
res["independent_evidence"] = ["reference only", "yes (genres not an input)", "NO - circular (genres are inputs)"]
res.to_csv(OUT + "evaluation_metrics.csv"); print("\nEVALUATION (K=10, 1500 random query titles)\n", res)

fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
for a, m, t in zip(ax, ["mean_genre_jaccard", "precision_at_10_shared_genre", "same_type_rate"],
                   ["Mean genre Jaccard", "Precision@10 (shares a genre)", "Same-type rate"]):
    bars = a.bar(range(3), res[m], color=["#999", "#221F1F", "#E50914"])
    bars[2].set_hatch("//"); bars[2].set_alpha(.45)
    a.set_title(t); a.set_xticks(range(3)); a.set_xticklabels(["Random", "No genres\n(fair test)", "Full*\n(circular)"])
    a.set_ylim(0, 1.1)
    for i, v in enumerate(res[m]): a.text(i, v + .02, f"{v:.2f}", ha="center")
fig.text(0.5, 0.01, "*The Full model uses genres as inputs and is scored on genre overlap, so its scores are circular and NOT independent evidence of quality.",
         ha="center", fontsize=8, color="#B00020")
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(OUT + "evaluation.png", dpi=130)
