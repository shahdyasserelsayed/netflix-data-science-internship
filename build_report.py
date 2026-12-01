"""Builds Auspify_Internship_Report.pdf from the outputs of the four tasks."""
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from PIL import Image as PI

GITHUB_URL = ""   # optional: repository URL, printed on the report title page when set
RED = colors.HexColor("#E50914")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=RED, fontSize=17, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
SM = ParagraphStyle("SM", parent=B, fontSize=8, textColor=colors.grey)
W = A4[0] - 4*cm

def img(path, width=W):
    w, h = PI.open(path).size
    return Image(path, width=width, height=width*h/w)
def tbl(df, colw=None):
    data = [list(df.columns)] + df.astype(str).values.tolist()
    t = Table(data, colWidths=colw, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#221F1F")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTSIZE", (0,0), (-1,-1), 8), ("GRID", (0,0), (-1,-1), .3, colors.lightgrey),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F5F5")])]))
    return t
def cell(t): return Paragraph(t, ParagraphStyle("cell", parent=B, fontSize=8, leading=10.5))
def bullets(items): return [Paragraph("&bull; " + i, B) for i in items]

S = []
S += [Spacer(1, 3*cm), Paragraph("Data Science Internship Report", ParagraphStyle("T", parent=ss["Title"], textColor=RED, fontSize=26)),
      Paragraph("Netflix Titles Dataset &ndash; Tasks 1, 2, 3 and 5", ParagraphStyle("S", parent=ss["Heading2"], alignment=1)),
      Spacer(1, 1*cm),
      Paragraph("<b>Intern:</b> Shahd Yasser Elsayed Ahmed<br/><b>Company:</b> Auspify Technologies<br/><b>Position:</b> Data Science Intern<br/>"
                "<b>Period:</b> 02/11/2026 &ndash; 02/12/2026", ParagraphStyle("c", parent=B, alignment=1, fontSize=11, leading=17)),
      Spacer(1, 1*cm),
      Paragraph("Tasks completed (4 of 6): Task 1 Data Cleaning &amp; Preprocessing (Easy) &bull; Task 2 Exploratory Data Analysis (Easy) &bull; "
                "Task 3 Recommendation System Analysis (Medium) &bull; Task 5 Machine Learning Classification Model (Advanced)",
                ParagraphStyle("c2", parent=B, alignment=1)),
      Spacer(1, 0.6*cm)]
if GITHUB_URL:
    S += [Paragraph(f"<b>Repository:</b> <link href='{GITHUB_URL}' color='blue'>{GITHUB_URL}</link>", ParagraphStyle("g", parent=B, alignment=1))]
S += [Spacer(1, 0.8*cm), Paragraph("Dataset source &amp; attribution", H2),
      Paragraph("The analysis uses <font face='Courier'>Dataset.csv</font>, supplied by Auspify Technologies with the internship task list (8,790 titles, 10 columns). "
                "Its structure matches the public <b>Netflix Movies and TV Shows</b> dataset on Kaggle, curated by <b>Shivam Bansal</b> and compiled from <b>Flixable</b>, "
                "a third-party Netflix catalogue tracker (listings up to 2021). The supplied file is a <i>modified version</i> of that dataset: it has fewer rows, "
                "no cast or description columns, and uses 'Not Given' as a placeholder. The exact preparation of the supplied file is not documented, so it is treated here as-is. "
                "The data describes catalogue metadata only (no viewing, revenue or user data). Netflix and Flixable are not affiliated with this work; "
                "original data rights remain with their respective owners, and the data is used here for educational purposes only.", B),
      PageBreak()]

# ---- Task 1
log = open("task1_cleaning/task1_cleaning_log.txt", encoding="utf-8").read()
S += [Paragraph("Task 1 &ndash; Data Cleaning &amp; Preprocessing", H1),
      Paragraph("<b>Goal:</b> prepare the raw Netflix file (8,790 rows, 10 columns) for analysis.", B), Spacer(1, 4),
      Paragraph("Issues found", H2)]
S += bullets(["<b>No true nulls</b>, but <b>hidden missing values</b>: the text <i>'Not Given'</i> stands in for 2,588 directors (29%) and 287 countries (3%). "
              "A plain <font face='Courier'>isnull()</font> check would have missed these.",
              "<b>4 content duplicates</b> &ndash; identical records that differ only in <font face='Courier'>show_id</font>; removed (8,786 rows remain).",
              "<b>Inconsistent formats:</b> <font face='Courier'>date_added</font> was text with 8-10 character variants (e.g. 9/5/2021); "
              "<font face='Courier'>duration</font> mixed minutes and seasons in one text column.",
              "14 titles were added to Netflix before their release year (kept, with the gap clipped to 0)."])
S += [Paragraph("Transformations", H2)]
S += bullets(["Placeholders &rarr; <i>Unknown</i>, with <font face='Courier'>director_missing</font> / <font face='Courier'>country_missing</font> flags so the information is not lost.",
              "Dates parsed to datetime; derived <font face='Courier'>year_added, month_added, weekday_added, years_to_netflix, decade</font>.",
              "Duration split into <font face='Courier'>duration_min</font> (movies) and <font face='Courier'>n_seasons</font> (TV shows).",
              "<font face='Courier'>is_international</font>: 1 = non-US, 0 = US, and <b>left missing for the 287 unknown-country titles</b> (they are not counted as international).",
              "Ratings grouped into <b>Kids / Teens / Adults / Unrated</b>; genres split into a list, with <font face='Courier'>primary_genre</font> and <font face='Courier'>n_genres</font>.",
              "Result: <b>data/netflix_clean.csv</b> &ndash; 8,786 rows &times; 29 columns, validated (unique IDs, no nulls in core fields)."])
S += [Spacer(1, 6), img("task1_cleaning/cleaning_summary.png", W*0.9), PageBreak()]

# ---- Task 2
S += [Paragraph("Task 2 &ndash; Exploratory Data Analysis", H1)]
S += [Paragraph("Key findings", H2)]
S += bullets([l.split(". ", 1)[1] for l in open("task2_eda/key_findings.txt").read().splitlines()[2:] if l.strip()])
S += [Spacer(1, 6), img("task2_eda/01_type_distribution.png"), img("task2_eda/02_top_countries.png", W*0.7), PageBreak(),
      img("task2_eda/03_country_type_mix.png", W*0.85), img("task2_eda/04_top_genres.png", W*0.7), PageBreak(),
      img("task2_eda/05_ratings.png", W*0.85), img("task2_eda/07_duration.png"), img("task2_eda/08_release_trend.png", W*0.85), PageBreak(),
      img("task2_eda/09_added_heatmap.png"), img("task2_eda/06_top_directors.png", W*0.6),
      Paragraph("More charts (correlation matrix) are in <font face='Courier'>task2_eda/</font>.", SM), PageBreak()]

# ---- Task 3
ev = pd.read_csv("task3_recommender/evaluation_metrics.csv").rename(columns={"Unnamed: 0": "Model"}).fillna("-")
ev.columns = ["Model", "Jaccard", "P@10", "Same type", "Coverage", "Independent evidence?"]
S += [Paragraph("Task 3 &ndash; Recommendation System Analysis", H1),
      Paragraph("<b>Approach:</b> content-based filtering. Each title becomes a 'soup' of tokens &ndash; type, rating, audience group, country, director(s) "
                "and genres (genres weighted &times;3). Tokens are lower-cased, punctuation-stripped and kept as single units "
                "(e.g. <i>dir_rajiv_chilaka</i>), then weighted with <b>TF-IDF</b>. Similarity between titles is the <b>cosine similarity</b> of these vectors; "
                "the top-N most similar titles are recommended. The dataset has no plot descriptions, so the model relies on metadata.", B),
      Paragraph("Example recommendations", H2),
      Paragraph("<b>Because you watched <i>Midnight Mass</i></b> (US, TV-MA, TV Dramas / Horror / Mysteries): Ratched, The Haunting of Hill House, "
                "The Haunting of Bly Manor, The Originals, The Mist, Penny Dreadful.<br/>"
                "<b>Because you watched <i>The Great British Baking Show</i></b>: Operation Gold Rush, The Great British Baking Show: Masterclass, "
                "The Repair Shop, Kitten Rescuers.<br/>"
                "<b>Because you watched <i>Motu Patlu in Wonderland</i></b>: other Motu Patlu films and Indian kids' movies such as Shiva: Journey to Plunotaria. "
                "(Full lists: <font face='Courier'>sample_recommendations.txt</font>.)", B),
      Paragraph("Evaluation (K=10, 1,500 random query titles)", H2), tbl(ev, [4.3*cm, 1.8*cm, 1.8*cm, 2*cm, 2*cm, 5.1*cm]), Spacer(1, 6),
      Paragraph("<b>Important &ndash; how to read these scores.</b> There are no user ratings, so quality is measured by genre overlap between a title and its recommendations. "
                "The <b>'full features' score (Jaccard 0.90) is circular</b>: genres are inputs to that model and are also the yardstick, so it is expected to be high and "
                "<b>is not independent evidence of recommendation quality</b>. It is kept only to show the upper bound. "
                "The <b>'no genres' model is the fair test</b>: using only type, rating, country and director it still beats random choice by about 2.7&times; on genre overlap (0.25 vs 0.09) and "
                "finds a shared genre for 47% of recommendations versus 24%. Even that is a proxy &ndash; it shows the model captures content similarity, not that viewers would like the picks. "
                "Coverage rises from 23% to 31% of the catalogue, so the model does not only recommend a few titles.", B),
      Paragraph("<b>Limitations:</b> no synopsis text, cast or user-behaviour data; cold-start items with unknown director/country rely mostly on genre. "
                "A production system would add plot descriptions and collaborative signals.", B), Spacer(1, 4),
      img("task3_recommender/evaluation.png"), PageBreak()]

# ---- Task 5
mc = pd.read_csv("task5_classification/model_comparison.csv")
sel = mc[mc.Selected].iloc[0]; run = mc[~mc.Selected].iloc[0]
gap = sel["CV macro-F1"] - run["CV macro-F1"]
base = mc[mc.Model.str.startswith("Baseline")].iloc[0]
show = mc.drop(columns="Selected").copy(); show.insert(1, "Chosen", ["yes" if x else "" for x in mc.Selected])
show = show.rename(columns={"CV macro-F1 std": "CV std"}).fillna("-")
rep = open("task5_classification/classification_report.txt").read()
def f1_of(cls):
    for l in rep.splitlines():
        if l.strip().startswith(cls): return float(l.split()[3])
import re, ast
_pl = [l for l in rep.splitlines() if l.startswith("Tuned-candidate params")][0]
_pp = ast.literal_eval(_pl.split(": ", 1)[1])
tuned_desc = f"max depth {_pp['clf__max_depth']}, min leaf {_pp['clf__min_samples_leaf']}, {_pp['clf__n_estimators']} trees"
imp = pd.read_csv("task5_classification/feature_importance.csv", index_col=0)["importance"]
S += [Paragraph("Task 5 &ndash; Machine Learning Classification Model", H1),
      Paragraph("<b>Problem:</b> predict a title's <b>audience group (Kids / Teens / Adults)</b> from its metadata. "
                "Predicting Movie vs TV Show was rejected deliberately: <i>duration</i> ('min' vs 'Seasons') and genre names ('TV Dramas') reveal the answer, which would give a misleadingly perfect score. "
                "Audience maturity is a realistic labelling / catalogue-planning question.", B),
      Paragraph("Method", H2)]
S += bullets(["<b>Data:</b> 8,704 titles with a rating (Unrated NR/UR removed). Classes: Adults 46%, Teens 44%, Kids 10% &ndash; imbalanced, so class weights and <b>macro-F1</b> are used.",
              "<b>Features:</b> release year, year added, years-to-Netflix, movie length, seasons, number of genres, director-missing flag, title length, country (top 15 + Other, one-hot), genres (multi-hot).",
              "<b>Split:</b> stratified 80/20 train/test (6,963 / 1,741).",
              "<b>Models:</b> majority baseline, Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, and a Random Forest tuned by grid search.",
              "<b>Model selection:</b> by <b>5-fold cross-validated macro-F1 on the training set only</b>. The tuned model's CV score uses nested cross-validation so tuning does not inflate it. "
              "Test-set metrics are calculated for every candidate and reported for comparison, but are <b>not</b> used for model selection; the held-out score of the chosen model is the performance estimate."])
S += [Paragraph("Results", H2), tbl(show, [4*cm, 1.4*cm, 2.2*cm, 1.6*cm, 2.1*cm, 2.2*cm, 2.2*cm]), Spacer(1, 6),
      Paragraph(f"<b>Selected model: {sel.Model}</b> &ndash; CV macro-F1 {sel['CV macro-F1']:.3f} &plusmn; {sel['CV macro-F1 std']:.3f}. "
                f"On the held-out test set it reaches <b>{sel['Test accuracy']:.1%} accuracy and {sel['Test macro-F1']:.3f} macro-F1</b>, versus {base['Test accuracy']:.0%} accuracy / "
                f"{base['Test macro-F1']:.2f} macro-F1 for always predicting the majority class. "
                f"The runner-up ({run.Model}, CV {run['CV macro-F1']:.3f}) is {gap:.3f} behind &ndash; "
                f"{'within one CV standard deviation, i.e. effectively tied' if gap < sel['CV macro-F1 std'] else 'clearly behind'}; "
                "Gradient Boosting is similarly close, and hyper-parameter tuning gave no measurable gain. "
                f"Test scores for all models are shown for comparison only and were not used to choose the model. The grid-search parameters ({tuned_desc}) belong to the tuned candidate, not to the selected model.", B),
      img("task5_classification/model_comparison.png", W*0.85), PageBreak(),
      Paragraph("Where the model succeeds and fails", H2),
      Paragraph(f"Kids content is recognised best (test F1 {f1_of('Kids'):.2f}) because genres such as <i>Children &amp; Family</i> are strong signals. "
                f"Teens is the hardest class (F1 {f1_of('Teens'):.2f}): TV-14/PG-13 content sits between Kids and Adults and is confused with both. "
                f"<b>Genres dominate feature importance</b> (macro-F1 falls by {imp.iloc[0]:.2f} when shuffled), followed by {imp.index[1].replace('_', ' ')} and {imp.index[2].replace('_', ' ')}; "
                "release and added dates contribute little. <font face='Courier'>is_international</font> is not used as a model input (the country one-hot already carries that information).", B),
      Spacer(1, 4)]
S += [Table([[img("task5_classification/confusion_matrix.png", W*0.46), img("task5_classification/feature_importance.png", W*0.52)]]), Spacer(1, 8)]

# ---- Feature ablation / leakage check
ab = pd.read_csv("task5_classification/ablation_results.csv")
A, Bn, C, D = ab.iloc[0], ab.iloc[1], ab.iloc[2], ab.iloc[3]
base_cv = mc[mc.Model.str.startswith("Baseline")].iloc[0]["CV macro-F1"]
assoc = pd.read_csv("task5_classification/genre_rating_association.csv", index_col=0)
def pct(g, c): return f"{assoc.loc[g, c]*100:.0f}%"
S += [Paragraph("Feature-ablation check: does <i>genres</i> leak the rating?", H2),
      Paragraph("Genres are by far the most important feature, so this section tests whether they reveal the target indirectly. Genres are not computed from the rating, but some labels are near-proxies: "
                f"<i>Children &amp; Family Movies</i> has {pct('Children & Family Movies','Adults')} Adults-rated titles and <i>Kids' TV</i> {pct(chr(75)+'ids'+chr(39)+' TV','Adults')}, "
                f"and {pct(chr(75)+'ids'+chr(39)+' TV','Kids')} of <i>Kids' TV</i> titles are Kids-rated. This is a diagnostic experiment (5-fold CV macro-F1 on the training set, same folds and model settings); "
                "it is <b>not</b> the main model.", B), Spacer(1, 4),
      tbl(ab.rename(columns={"Change vs A": "Change vs A"}).round(3), [6.2*cm, 2.2*cm, 1.6*cm, 2.2*cm, 2.2*cm, 2.2*cm]), Spacer(1, 4)]
interp = (f"Removing genres lowers CV macro-F1 from {A['CV macro-F1']:.3f} to {Bn['CV macro-F1']:.3f} ({Bn['Change vs A']:+.3f}) and Kids-F1 from {A['CV Kids-F1']:.2f} to {Bn['CV Kids-F1']:.2f}, "
          f"so genres carry most of the signal. Genres alone reach {C['CV macro-F1']:.3f}. "
          f"Removing only the two kids-labelled genres gives {D['CV macro-F1']:.3f} ({D['Change vs A']:+.3f}) with Kids-F1 {D['CV Kids-F1']:.2f}: ")
interp += ("the model is therefore partly leaning on those explicit kids labels for the Kids class, while the Teens/Adults separation still comes from the other genres, country and length. "
           if D["CV Kids-F1"] < A["CV Kids-F1"] - 0.05 else
           "the Kids class is still recognised without those labels, so the result does not depend on them alone. ")
interp += (f"All settings stay well above the {base_cv:.2f} majority-baseline macro-F1. "
           "Conclusion: genres are a legitimate content feature available independently of the rating label (not strict target leakage), but they overlap with the target, "
           "so the main model is kept as is and its scores should be read with that overlap in mind. "
           "A deployment that predicts ratings for brand-new titles would need to confirm that genre tags are assigned before ratings.")
S += [Paragraph(interp, B), img("task5_classification/ablation.png", W*0.75), PageBreak()]

# ---- Conclusions
S += [Paragraph("Business insights &amp; recommendations", H1),
      Paragraph("Each recommendation is tied to evidence from this dataset and carries the caveat that limits it. They are <b>hypotheses to test with viewing data</b>, not proven conclusions.", B), Spacer(1, 4)]
rec = [["Insight", "Evidence (this dataset)", "Suggested action", "Caveat"],
       [cell("Kids/family content is thin"), cell("Kids-rated titles are ~10% of the catalogue; Adults 46%, Teens 43%."),
        cell("Review demand for kids/family titles (watch-time, household data) before commissioning or licensing more."), cell("Counts show supply, not demand; a small share may be deliberate.")],
       [cell("Format mix differs by market"), cell("TV-led: Pakistan (83% TV), South Korea, Japan. Movie-led: India (92% movies), US (74%)."),
        cell("Use as a starting hypothesis for regional format investment; check against viewing data per market."), cell("Reflects what is listed in this snapshot (licensing, data collection), not necessarily production or audience.")],
       [cell("Metadata gaps"), cell("29% of titles lack a director; 3% lack a country."),
        cell("Enforce required fields at ingestion and back-fill known gaps; recommendations depend on these fields."), cell("'Missing' was recorded as text, so it can silently pass null checks.")],
       [cell("'More like this' row"), cell("Metadata-only recommender beats random ~2.7x on genre overlap even without genre input (Task 3)."),
        cell("Use as a cold-start/fallback recommender; A/B test click-through before relying on it."), cell("Evaluated with a genre-overlap proxy, no real user feedback.")],
       [cell("Rating QA flag"), cell(f"Classifier: {sel['Test accuracy']:.0%} accuracy, Teens F1 {f1_of('Teens'):.2f}."),
        cell("Use only to queue titles whose rating disagrees with the prediction for human review."), cell("Not accurate enough for automatic labelling; near-duplicate titles (franchises) may flatter scores.")]]
t = Table(rec, colWidths=[2.6*cm, 4.6*cm, 5.2*cm, 4.6*cm], repeatRows=1)
t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#221F1F")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTSIZE", (0,0), (-1,0), 8), ("VALIGN", (0,0), (-1,-1), "TOP"), ("GRID", (0,0), (-1,-1), .3, colors.lightgrey),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F5F5")])]))
S += [t, Spacer(1, 10), Paragraph("Limitations", H1)]
S += bullets(["<b>Snapshot, not live data:</b> the catalogue ends in 2021 and is a modified copy of a public dataset (see attribution); conclusions may not describe Netflix today.",
              "<b>Metadata only:</b> no viewership, revenue, cast or synopsis, so nothing here measures popularity or success. Findings are associations, not causes.",
              "<b>Missing-value handling:</b> 'Not Given' directors/countries were recoded to 'Unknown' with flags; country-based statistics (e.g. the 62% non-US share) use only titles with a known country.",
              "<b>Derived labels:</b> audience groups are a grouping of rating codes defined in this project; Unrated titles (NR/UR) are excluded from Task 5.",
              "<b>Recommender evaluation is a proxy:</b> genre overlap, not user satisfaction. Scores that include genres as inputs are circular and are shown only for completeness.",
              "<b>Genre overlap with the target:</b> genres are the strongest feature and some labels (Kids' TV, Children &amp; Family) almost determine a Kids rating; the ablation experiment quantifies this but cannot remove it, so scores describe prediction from catalogue metadata, not from independent content signals.",
              "<b>Classifier:</b> random train/test split, so sequels and series of the same franchise can appear on both sides and slightly flatter results; cross-validation scores are the more conservative guide.",
              "<b>Scope:</b> Tasks 4 (forecasting) and 6 (dashboard) are outside this submission, which covers four of the six assigned tasks."])
S += [Spacer(1, 6), Paragraph("Next steps: add synopsis text (TF-IDF/embeddings), validate the recommender with user feedback, split train/test by franchise, and extend to forecasting (Task 4).", B)]
doc = SimpleDocTemplate("Auspify_Internship_Report.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                        title="Auspify Data Science Internship Report", author="Shahd Yasser Elsayed Ahmed")
doc.build(S)


# ---------- keep README numbers in sync with this run ----------
import re as _re
env = open("task5_classification/run_environment.txt").read().strip()
block = (f"<!-- RESULTS_START (auto-generated by build_report.py) -->\n"
 f"- **Task 3:** no-genres recommender genre-Jaccard {ev.iloc[1,1]} vs random {ev.iloc[0,1]} (about 2.7x); the full-feature score ({ev.iloc[2,1]}) is circular (genres are inputs) and is not independent evidence.\n"
 f"- **Task 5:** selected by 5-fold CV macro-F1 on the training set: **{sel.Model}** - CV macro-F1 {sel['CV macro-F1']:.3f} +/- {sel['CV macro-F1 std']:.3f}; "
 f"held-out test accuracy {sel['Test accuracy']:.1%}, test macro-F1 {sel['Test macro-F1']:.3f} (majority baseline {base['Test accuracy']:.0%} / {base['Test macro-F1']:.2f}). "
 f"Test metrics are reported for all candidates for comparison only and were not used for selection. Runner-up {run.Model} (CV {run['CV macro-F1']:.3f}) is {'statistically tied' if gap < sel['CV macro-F1 std'] else 'behind'}.\n"
 f"- **Task 5 feature ablation (genres):** CV macro-F1 all features {A['CV macro-F1']:.3f}; without genres {Bn['CV macro-F1']:.3f}; genres only {C['CV macro-F1']:.3f}; "
 f"genres minus kids-labelled genres {D['CV macro-F1']:.3f}. Diagnostic only - the main model is unchanged.\n"
 f"- Figures above were generated by the pipeline run recorded here ({env}); exact decimals can differ slightly on other library versions.\n"
 f"<!-- RESULTS_END -->")
rd = open("README.md", encoding="utf-8").read()
if "<!-- RESULTS_START" in rd:
    rd = _re.sub(r"<!-- RESULTS_START.*?<!-- RESULTS_END -->", lambda m: block, rd, flags=_re.S)
    open("README.md", "w", encoding="utf-8").write(rd)
