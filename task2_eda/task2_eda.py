"""Task 2 - Exploratory Data Analysis (Netflix). Run from project root after Task 1."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

OUT = "task2_eda/"
sns.set_theme(style="whitegrid", palette=["#E50914", "#221F1F"])
RED, DARK = "#E50914", "#221F1F"
df = pd.read_csv("data/netflix_clean.csv", parse_dates=["date_added"])
df["genres"] = df.genres.str.split("|")
known = df[df.country != "Unknown"]
F = []                                   # findings
def save(name): plt.tight_layout(); plt.savefig(OUT + name, dpi=130); plt.close()

# Step 1: structure & statistics
with open(OUT + "summary_statistics.txt", "w") as f:
    f.write(f"Shape: {df.shape}\n\nNumeric summary:\n{df.describe().T.round(2).to_string()}\n\n")
    f.write(f"Categorical summary:\n{df[['type','country','rating','rating_group','primary_genre']].describe().T.to_string()}\n")
print(df.describe().T.round(2))

# Step 2: content by type
tc = df.type.value_counts()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].pie(tc, labels=tc.index, autopct="%1.1f%%", colors=[RED, DARK], startangle=90, textprops={"color": "w", "weight": "bold"})
ax[0].set_title("Movies vs TV Shows")
yt = df.groupby(["year_added", "type"]).size().unstack(fill_value=0)
yt = yt[yt.index >= 2012]
yt.plot(kind="bar", stacked=True, ax=ax[1], color=[RED, DARK]); ax[1].set_title("Titles added per year"); ax[1].set_xlabel("")
save("01_type_distribution.png")
F.append(f"Movies make up {tc['Movie']/len(df):.1%} of the catalogue ({tc['Movie']:,}) and TV Shows {tc['TV Show']/len(df):.1%} ({tc['TV Show']:,}).")
peak = df.year_added.value_counts().idxmax()
F.append(f"The most titles were added in {peak} ({df.year_added.value_counts().max():,}).")

# Step 3: top countries & categories
top_c = known.country.value_counts().head(10)
plt.figure(figsize=(8, 4.5)); sns.barplot(x=top_c.values, y=top_c.index, color=RED)
plt.title("Top 10 producing countries (excluding unknown)"); plt.xlabel("Titles"); save("02_top_countries.png")
F.append(f"Top countries: " + ", ".join(f"{k} ({v:,})" for k, v in top_c.head(5).items()) + f". Country is unknown for {(df.country=='Unknown').sum()} titles.")

ct = pd.crosstab(known.country.where(known.country.isin(top_c.index[:8])).dropna(),
                 known.type[known.country.isin(top_c.index[:8])], normalize="index") * 100
ct.sort_values("TV Show").plot(kind="barh", stacked=True, figsize=(8, 4.5), color=[RED, DARK])
plt.title("Movie / TV Show mix by country (%)"); plt.ylabel(""); plt.legend(loc="upper left", bbox_to_anchor=(1, 1)); save("03_country_type_mix.png")
mix = ct["TV Show"].sort_values()
F.append(f"{mix.index[-1]} has the highest TV-Show share among top countries ({mix.iloc[-1]:.0f}%); {mix.index[0]} the lowest ({mix.iloc[0]:.0f}%).")

g = df.explode("genres")
tg = g.genres.value_counts().head(12)
plt.figure(figsize=(8, 5)); sns.barplot(x=tg.values, y=tg.index, color=DARK); plt.title("Top 12 genres / categories"); plt.xlabel("Titles"); save("04_top_genres.png")
F.append("Top categories: " + ", ".join(f"{k} ({v:,})" for k, v in tg.head(5).items()) + ".")

order = df.rating.value_counts().index
plt.figure(figsize=(9, 4)); sns.countplot(data=df, x="rating", hue="type", order=order, palette=[RED, DARK])
plt.title("Content ratings by type"); plt.xticks(rotation=45); save("05_ratings.png")
rg = df.rating_group.value_counts(normalize=True)
F.append(f"Ratings skew mature: Adults {rg['Adults']:.0%}, Teens {rg['Teens']:.0%}, Kids {rg['Kids']:.0%} of titles (rest unrated). TV-MA is the most common rating ({(df.rating=='TV-MA').mean():.0%}).")

top_d = df[df.director != "Unknown"].director.str.split(", ").explode().value_counts().head(10)
plt.figure(figsize=(8, 4.5)); sns.barplot(x=top_d.values, y=top_d.index, color=RED); plt.title("Top 10 directors"); plt.xlabel("Titles"); save("06_top_directors.png")
F.append(f"{df.director_missing.mean():.0%} of titles have no director listed; most frequent director: {top_d.index[0]} ({top_d.iloc[0]} titles).")

intl = known.is_international.mean()
F.append(f"Among the {len(known):,} titles with a known country, {intl:.0%} were produced outside the United States.")

# Step 4: key metric visuals
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df.duration_min.dropna(), bins=40, color=RED, ax=ax[0]); ax[0].set_title("Movie duration (min)")
med = df.duration_min.median(); ax[0].axvline(med, color=DARK, ls="--"); ax[0].text(med + 3, ax[0].get_ylim()[1]*.9, f"median {med:.0f}")
sns.countplot(x=df.n_seasons.dropna().astype(int).clip(upper=8), color=DARK, ax=ax[1]); ax[1].set_title("TV Show seasons (8 = 8+)")
ax[1].set_xlabel("Seasons"); save("07_duration.png")
F.append(f"Median movie length is {med:.0f} min; {(df.n_seasons==1).sum()/df.n_seasons.notna().sum():.0%} of TV shows have just one season.")

rel = df.groupby(["release_year", "type"]).size().unstack(fill_value=0); rel = rel[rel.index >= 1990]
rel.plot(figsize=(9, 4), color=[RED, DARK], lw=2); plt.title("Titles by release year (1990+)"); plt.xlabel("Release year"); save("08_release_trend.png")
F.append(f"Most titles were released after 2000; {(df.release_year>=2015).mean():.0%} were released in 2015 or later, and the median gap between release and arrival on Netflix is {df.years_to_netflix.median():.0f} year(s).")

pv = df.groupby(["year_added", "month_added"]).size().unstack(fill_value=0); pv = pv[pv.index >= 2015]
plt.figure(figsize=(10, 4)); sns.heatmap(pv, cmap="Reds", annot=True, fmt="d", cbar=False)
plt.title("Titles added: year x month"); plt.xlabel("Month"); save("09_added_heatmap.png")
mo = df.month_name.value_counts()
F.append(f"{mo.index[0]} is the busiest month for additions ({mo.iloc[0]:,}); {mo.index[-1]} is the quietest ({mo.iloc[-1]:,}).")

numeric = df[["release_year", "year_added", "years_to_netflix", "n_genres", "title_length", "type_code", "is_international"]]
plt.figure(figsize=(7, 5.5)); sns.heatmap(numeric.astype(float).corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0); plt.title("Correlation matrix (is_international excludes unknown countries)", fontsize=9); save("10_correlation.png")

# Step 5: findings
txt = "KEY FINDINGS (auto-generated from the data)\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(F, 1))
open(OUT + "key_findings.txt", "w").write(txt); print(txt)
