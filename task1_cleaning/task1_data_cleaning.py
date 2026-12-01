"""Task 1 - Data Cleaning & Preprocessing (Netflix dataset)
Run from the project root:  python task1_cleaning/task1_data_cleaning.py
"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "task1_cleaning/"
log = []
def say(msg=""):
    print(msg); log.append(msg)

# ---- Step 1: import ---------------------------------------------------------
df = pd.read_csv("data/Dataset.csv")
raw = df.copy()
say(f"STEP 1 - Imported dataset: {df.shape[0]} rows x {df.shape[1]} columns")
say(f"Columns: {list(df.columns)}\n")
say("Data types:\n" + df.dtypes.astype(str).to_string() + "\n")

# ---- Step 2: missing & duplicate records -----------------------------------
say("STEP 2 - Missing / duplicate analysis")
say("Real nulls per column:\n" + df.isna().sum().to_string())
text_cols = ["show_id","type","director","country","date_added","rating","duration","listed_in"]
for c in text_cols + ["title"]:
    df[c] = df[c].astype(str).str.strip()          # remove stray whitespace
placeholders = {c: int(df[c].str.lower().isin(["not given", "unknown", "nan", ""]).sum()) for c in text_cols}
placeholders = {k: v for k, v in placeholders.items() if v}
say(f"\nHidden missing values (placeholder text 'Not Given'): {placeholders}")
say(f"Exact duplicate rows: {df.duplicated().sum()}")
content_cols = [c for c in df.columns if c != "show_id"]
n_dup = int(df.duplicated(subset=content_cols).sum())
say(f"Content duplicates (identical except show_id): {n_dup}")
say(f"Duplicate show_id: {df.show_id.duplicated().sum()}\n")

# ---- Step 3: handle nulls, duplicates, inconsistent formats -----------------
say("STEP 3 - Cleaning")
before = len(df)
df = df.drop_duplicates(subset=content_cols, keep="first").reset_index(drop=True)
say(f"Removed {before-len(df)} content-duplicate rows -> {len(df)} rows remain")

for c in ["director", "country"]:
    df[f"{c}_missing"] = df[c].str.lower().eq("not given").astype(int)   # keep a flag
    df[c] = df[c].replace(r"(?i)^not given$", "Unknown", regex=True)
say("Replaced 'Not Given' with 'Unknown' in director and country (missing-value flags kept)")

for c in ["title", "director", "country", "listed_in"]:
    df[c] = df[c].str.replace(r"\s+", " ", regex=True)

df["date_added"] = pd.to_datetime(df["date_added"], format="%m/%d/%Y", errors="coerce")
say(f"Parsed date_added to datetime (unparseable: {df.date_added.isna().sum()})")

# ---- Step 4: transform categorical & date columns ---------------------------
say("\nSTEP 4 - Transformations / feature engineering")
df["year_added"]  = df.date_added.dt.year
df["month_added"] = df.date_added.dt.month
df["month_name"]  = df.date_added.dt.month_name()
df["weekday_added"] = df.date_added.dt.day_name()
neg = int((df.year_added - df.release_year < 0).sum())
df["years_to_netflix"] = (df.year_added - df.release_year).clip(lower=0)
say(f"Titles added before their release year: {neg} -> years_to_netflix clipped to 0")

dur = df.duration.str.extract(r"(\d+)\s*(\w+)")
df["duration_value"] = dur[0].astype(int)
df["duration_unit"] = np.where(dur[1].str.startswith("Season"), "Seasons", "min")
df["duration_min"]  = np.where(df.type == "Movie", df.duration_value, np.nan)
df["n_seasons"]     = np.where(df.type == "TV Show", df.duration_value, np.nan)

rating_map = {"TV-Y":"Kids","TV-Y7":"Kids","TV-Y7-FV":"Kids","TV-G":"Kids","G":"Kids",
              "TV-PG":"Teens","PG":"Teens","TV-14":"Teens","PG-13":"Teens",
              "TV-MA":"Adults","R":"Adults","NC-17":"Adults",
              "NR":"Unrated","UR":"Unrated"}
df["rating_group"] = df.rating.map(rating_map)

df["genres"] = df.listed_in.str.split(", ")
df["primary_genre"] = df.genres.str[0]
df["n_genres"] = df.genres.str.len()
# 1 = produced outside the US, 0 = US, <NA> = country unknown (must NOT be counted as international)
df["is_international"] = (df.country != "United States").astype("Int64").mask(df.country == "Unknown")
say(f"is_international: {int((df.is_international==1).sum())} non-US, {int((df.is_international==0).sum())} US, "
    f"{int(df.is_international.isna().sum())} unknown country left as missing (not treated as international)")
df["title_length"] = df.title.str.len()
df["type_code"] = (df.type == "TV Show").astype(int)
df["decade"] = (df.release_year // 10 * 10).astype(int)
say("Created: year_added, month_added, month_name, weekday_added, years_to_netflix, duration_value/unit, "
    "duration_min, n_seasons, rating_group, genres, primary_genre, n_genres, is_international, "
    "title_length, type_code, decade")

# ---- Step 5: save clean dataset --------------------------------------------
say("\nSTEP 5 - Final validation and export")
assert df.show_id.is_unique
assert df[["type","title","release_year","rating","duration","date_added"]].isna().sum().sum() == 0
out = df.copy(); out["genres"] = out["genres"].str.join("|")
out["date_added"] = out["date_added"].dt.strftime("%Y-%m-%d")
out.to_csv("data/netflix_clean.csv", index=False)
say(f"Clean shape: {out.shape}; saved to data/netflix_clean.csv")
say("\nClean-data sample (first 3 rows):\n" + out.head(3).T.to_string())
with open(OUT + "task1_cleaning_log.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
miss = pd.Series({"director": (raw.director=="Not Given").sum(), "country": (raw.country=="Not Given").sum()})
miss.plot.bar(ax=ax[0], color="#E50914"); ax[0].set_title("Hidden missing values in raw data ('Not Given')")
ax[0].tick_params(axis="x", rotation=0); ax[0].set_ylim(0, miss.max()*1.15)
for i,v in enumerate(miss): ax[0].text(i, v, f"{v} ({v/len(raw):.1%})", ha="center", va="bottom")
rows = pd.Series({"Raw rows": len(raw), "Duplicates removed": before-len(df), "Clean rows": len(df)})
rows.plot.bar(ax=ax[1], color=["#999","#E50914","#221F1F"]); ax[1].set_title("Row counts")
ax[1].tick_params(axis="x", rotation=0); ax[1].set_ylim(0, rows.max()*1.15)
for i,v in enumerate(rows): ax[1].text(i, v, str(v), ha="center", va="bottom")
plt.tight_layout(); plt.savefig(OUT + "cleaning_summary.png", dpi=130)
