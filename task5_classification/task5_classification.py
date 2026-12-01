"""Task 5 - ML classification: predict a title's AUDIENCE GROUP (Kids / Teens / Adults) from content features.
Why not Movie-vs-TV? 'duration' (min vs Seasons) and genres ('TV Dramas') give the answer away - a leaky target.
Predicting audience maturity is a genuine, non-trivial business question (content labelling / catalogue planning).
Run from project root after Task 1.
"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance

OUT = "task5_classification/"; SEED = 42
df = pd.read_csv("data/netflix_clean.csv")

# Step 1: select & prepare features
data = df[df.rating_group.isin(["Kids", "Teens", "Adults"])].copy()          # drop 'Unrated' (NR/UR) - no label
top_countries = data.country.value_counts().head(15).index
data["country_grp"] = data.country.where(data.country.isin(top_countries), "Other")
data["is_movie"] = (data.type == "Movie").astype(int)
features_num = ["release_year", "year_added", "years_to_netflix", "duration_min", "n_seasons", "n_genres",
                "director_missing", "is_movie", "title_length"]
data[["duration_min", "n_seasons"]] = data[["duration_min", "n_seasons"]].fillna(0)
X = data[features_num + ["country_grp", "genres"]]; y = data.rating_group
print("Class balance:\n", y.value_counts(normalize=True).round(3).to_string())

pre = ColumnTransformer([
    ("num", StandardScaler(), features_num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["country_grp"]),
    ("genre", CountVectorizer(tokenizer=lambda s: s.split("|"), lowercase=False, token_pattern=None, binary=True), "genres"),
], sparse_threshold=0)

# Step 2: train / test split (stratified)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train {Xtr.shape[0]} | Test {Xte.shape[0]}")

# Step 3: train several classifiers.
# MODEL SELECTION RULE: the winner is chosen ONLY by 5-fold cross-validated macro-F1 on the TRAINING set.
# Test-set metrics are computed for ALL candidates and reported for comparison only; they are never used to select the model.
from sklearn.model_selection import cross_validate
models = {
    "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced"),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = {"f1": "f1_macro", "acc": "accuracy"}
rows, fitted = [], {}
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("clf", m)])
    r = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=SCORING)
    pipe.fit(Xtr, ytr); p_ = pipe.predict(Xte); fitted[name] = pipe
    rows.append({"Model": name, "CV macro-F1": r["test_f1"].mean(), "CV macro-F1 std": r["test_f1"].std(),
                 "CV accuracy": r["test_acc"].mean(), "Test accuracy": accuracy_score(yte, p_),
                 "Test macro-F1": f1_score(yte, p_, average="macro")})
    print(f"{name:24s} CV macroF1 {r['test_f1'].mean():.3f}+-{r['test_f1'].std():.3f}  CV acc {r['test_acc'].mean():.3f}")

# Tuned Random Forest. Tuning uses an inner 3-fold grid search; its CV score is obtained with NESTED CV (outer = same 5 folds),
# so the tuning itself does not inflate the number used for model selection.
rf_grid = {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]}
def make_grid():
    return GridSearchCV(Pipeline([("pre", pre), ("clf", RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=SEED))]),
                        rf_grid, cv=3, scoring="f1_macro", n_jobs=1)
r = cross_validate(make_grid(), Xtr, ytr, cv=cv, scoring=SCORING)
grid = make_grid().fit(Xtr, ytr); fitted["Random Forest (tuned)"] = grid.best_estimator_
p_ = grid.predict(Xte)
rows.append({"Model": "Random Forest (tuned)", "CV macro-F1": r["test_f1"].mean(), "CV macro-F1 std": r["test_f1"].std(),
             "CV accuracy": r["test_acc"].mean(), "Test accuracy": accuracy_score(yte, p_), "Test macro-F1": f1_score(yte, p_, average="macro")})
print("Best RF params (final fit on full training set):", grid.best_params_)

# Step 4: select by CV macro-F1, then evaluate the selected model on the held-out test set
res = pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False).reset_index(drop=True)
best = res.loc[0, "Model"]; res["Selected"] = res.Model.eq(best)
res = res.round(3); res.to_csv(OUT + "model_comparison.csv", index=False)
runner = res.loc[1]; gap = res.loc[0, "CV macro-F1"] - runner["CV macro-F1"]
bp = fitted[best].predict(Xte)
rep = classification_report(yte, bp, digits=3)
note = (f"Selection rule: highest 5-fold CV macro-F1 on the training set (test set not used for selection).\n"
        f"Selected: {best} (CV macro-F1 {res.loc[0,'CV macro-F1']:.3f} +- {res.loc[0,'CV macro-F1 std']:.3f}); runner-up {runner.Model} "
        f"{runner['CV macro-F1']:.3f}; gap {gap:.3f} "
        f"({'within' if gap < res.loc[0,'CV macro-F1 std'] else 'larger than'} one CV standard deviation).\n"
        f"Note: the grid-search parameters below belong to the 'Random Forest (tuned)' candidate only, NOT to the selected model "
        f"('{best}'){' - it uses the fixed settings n_estimators=300, min_samples_leaf=2' if best == 'Random Forest' else ''}.\n"
        f"Tuned-candidate params: {grid.best_params_}\n"
        f"Test metrics are reported for comparison and were not used for model selection.\n\n"
        f"Held-out test report for the selected model ({best}):\n")
open(OUT + "classification_report.txt", "w").write(note + rep); print("\n" + note + rep)

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(confusion_matrix(yte, bp, labels=["Kids", "Teens", "Adults"]), display_labels=["Kids", "Teens", "Adults"]).plot(ax=ax, cmap="Reds", colorbar=False)
ax.set_title(f"Confusion matrix (test) - {best}", fontsize=9); plt.tight_layout(); plt.savefig(OUT + "confusion_matrix.png", dpi=130); plt.close()

# Step 5: compare models (CV macro-F1 with error bars = selection metric; test scores shown for reference)
r = res.sort_values("CV macro-F1").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.5, 4.5)); h = 0.38; yy = np.arange(len(r))
ax.barh(yy + h/2, r["CV macro-F1"], h, xerr=r["CV macro-F1 std"], color="#E50914", label="CV macro-F1 (selection metric)", capsize=3)
ax.barh(yy - h/2, r["Test macro-F1"], h, color="#221F1F", label="Test macro-F1 (reference)")
for i in range(len(r)):
    ax.text(r["CV macro-F1"][i] + r["CV macro-F1 std"][i] + .005, i + h/2, f"{r['CV macro-F1'][i]:.3f}", va="center", fontsize=8)
    ax.text(r["Test macro-F1"][i] + .005, i - h/2, f"{r['Test macro-F1'][i]:.3f}", va="center", fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels(r.Model); ax.set_xlim(0, 1)
ax.set_title("Model comparison - selection by cross-validated macro-F1"); ax.legend(loc="lower right", fontsize=8); plt.tight_layout()
plt.savefig(OUT + "model_comparison.png", dpi=130); plt.close()

# feature importance (permutation, on raw feature groups)
imp = permutation_importance(fitted[best], Xte, yte, n_repeats=8, random_state=SEED, scoring="f1_macro", n_jobs=1)
imp = pd.Series(imp.importances_mean, index=X.columns).sort_values()
plt.figure(figsize=(7, 4.5)); imp.plot.barh(color="#E50914"); plt.title("Permutation importance on test set (drop in macro-F1)", fontsize=9); plt.tight_layout()
plt.savefig(OUT + "feature_importance.png", dpi=130); plt.close()
imp.sort_values(ascending=False).round(4).to_csv(OUT + "feature_importance.csv", header=["importance"])
print("\nTop features:\n", imp.sort_values(ascending=False).head(6).round(4).to_string())

# =====================================================================================
# FEATURE-ABLATION / LEAKAGE CHECK  (genres is by far the most important feature)
# Question: does 'genres' indirectly reveal the rating? Genres are NOT derived from the target, but some labels
# ('Children & Family Movies', "Kids' TV") never co-occur with Adults ratings, so they act as near-proxies.
# All scores below are 5-fold CV macro-F1 on the TRAINING set (same folds), using the selected model's settings.
# This is a diagnostic experiment; it does NOT replace the main model.
# =====================================================================================
from sklearn.base import clone
from sklearn.metrics import make_scorer
import sys, sklearn

KIDS_GENRES = {"Children & Family Movies", "Kids' TV"}
def make_pre(num=True, cat=True, genre=True, drop_kids=False):
    tk = (lambda s: [g for g in s.split("|") if g not in KIDS_GENRES]) if drop_kids else (lambda s: s.split("|"))
    parts = []
    if num:   parts.append(("num", StandardScaler(), features_num))
    if cat:   parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["country_grp"]))
    if genre: parts.append(("genre", CountVectorizer(tokenizer=tk, lowercase=False, token_pattern=None, binary=True), "genres"))
    return ColumnTransformer(parts, sparse_threshold=0)

kids_f1 = make_scorer(lambda yt, yp: f1_score(yt, yp, labels=["Kids"], average="macro"))
abl_model = models.get(best, models["Random Forest"])
settings = {
    "A. All features (main model)": make_pre(),
    "B. Without genres": make_pre(genre=False),
    "C. Genres only": make_pre(num=False, cat=False),
    "D. Genres minus kids-labelled genres": make_pre(drop_kids=True),
}
arows = []
for name, pre_ in settings.items():
    r = cross_validate(Pipeline([("pre", pre_), ("clf", clone(abl_model))]), Xtr, ytr, cv=cv,
                       scoring={"f1": "f1_macro", "acc": "accuracy", "kids": kids_f1})
    arows.append({"Setting": name, "CV macro-F1": r["test_f1"].mean(), "CV std": r["test_f1"].std(),
                  "CV accuracy": r["test_acc"].mean(), "CV Kids-F1": r["test_kids"].mean()})
    print(f"{name:40s} CV macro-F1 {arows[-1]['CV macro-F1']:.3f}+-{arows[-1]['CV std']:.3f}  Kids-F1 {arows[-1]['CV Kids-F1']:.3f}")
ab = pd.DataFrame(arows); ab["Change vs A"] = ab["CV macro-F1"] - ab.loc[0, "CV macro-F1"]
ab.round(3).to_csv(OUT + "ablation_results.csv", index=False)

g = data.assign(g=data.genres.str.split("|")).explode("g").reset_index(drop=True)
assoc = pd.crosstab(g["g"], g["rating_group"], normalize="index")[["Kids", "Teens", "Adults"]]
assoc["n_titles"] = g["g"].value_counts()
assoc = assoc.sort_values("n_titles", ascending=False)
pd.concat([assoc.head(12), assoc.loc[[k for k in KIDS_GENRES if k in assoc.index]]]).drop_duplicates().round(3).to_csv(OUT + "genre_rating_association.csv")

fig, ax = plt.subplots(figsize=(8, 3.6)); a_ = ab.iloc[::-1]
ax.barh(a_["Setting"], a_["CV macro-F1"], xerr=a_["CV std"], color="#221F1F", capsize=3)
ax.barh(a_["Setting"].iloc[-1:], a_["CV macro-F1"].iloc[-1:], color="#E50914")
for i, v in enumerate(a_["CV macro-F1"]): ax.text(v + .02, i, f"{v:.3f}", va="center", fontsize=8)
ax.axvline(res.loc[res.Model.str.startswith("Baseline"), "CV macro-F1"].iloc[0], color="grey", ls="--")
ax.set_xlim(0, 1); ax.set_title("Feature ablation: CV macro-F1 (dashed = majority baseline)", fontsize=10); plt.tight_layout()
plt.savefig(OUT + "ablation.png", dpi=130); plt.close()
with open(OUT + "run_environment.txt", "w") as f:
    f.write(f"python {sys.version.split()[0]}; pandas {pd.__version__}; numpy {np.__version__}; scikit-learn {sklearn.__version__}\n")
print("\nAblation:\n", ab.round(3).to_string(index=False))
