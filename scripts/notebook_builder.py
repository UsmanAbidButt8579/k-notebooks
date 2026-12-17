#!/usr/bin/env python3
"""Build a complete EDA + ML Kaggle notebook for ANY tabular CSV, with no AI involved.

Every sentence in the notebook that states a finding is produced by code from the data,
so the text always matches the numbers. Only generic, always-true caveats are fixed text.

Usage:  python notebook_builder.py data.csv --title "My title" --out nb.ipynb
"""
import argparse, re, sys
from pathlib import Path
import nbformat as nbf
import pandas as pd
import numpy as np

AUTHOR = 'Usman Abid Butt'
LINKEDIN = 'https://www.linkedin.com/in/usman-abid-b-85b961186/'
GITHUB = 'https://github.com/UsmanAbidButt8579'
XURL = 'https://x.com/UsmanButt851329'
ICON = 'https://raw.githubusercontent.com/FortAwesome/Font-Awesome/6.x/svgs/brands/{}.svg'
KEYWORDS = ['target', 'label', 'class', 'price', 'survived', 'churn', 'outcome', 'diagnosis', 'status',
            'rating', 'score', 'salary', 'income', 'default', 'quality', 'species', 'result', 'y']


def read_csv_any(path):
    for enc in ('utf-8', 'latin-1'):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError('cannot decode file')


def pick_target(df):
    """Return (column, reason) or (None, why). Mirrors the logic inside the notebook."""
    n = len(df)
    cands = []
    for c in df.columns:
        s = df[c]
        if s.isna().mean() > 0.05 or s.nunique() < 2:
            continue
        if not pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            continue
        if s.nunique() == n:
            continue
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10 or 2 <= s.nunique() <= 10:
            cands.append(c)
    if not cands:
        return None, 'no suitable column'
    for kw in KEYWORDS:
        for c in cands:
            if re.fullmatch(kw, str(c).lower()) or (kw != 'y' and kw in str(c).lower()):
                return c, f'its name contains "{kw}"'
    if df.columns[-1] in cands:
        return df.columns[-1], 'it is the last column of the file, where datasets usually keep the label'
    return cands[0], 'it is the first column that is a usable label'


HEADER = f"""# {{title}}
### {{subtitle}}

Author: {AUTHOR}\\
[<img src="{ICON.format('linkedin')}" width="50" height="50">]({LINKEDIN})
[<img src="{ICON.format('github')}" width="50" height="50">]({GITHUB})
[<img src="{ICON.format('twitter')}" width="50" height="50">]({XURL})
"""

INTRO = """## What this notebook does

An end-to-end look at the **{ds_title}** dataset: data quality, distributions, relationships, and a
machine-learning model to predict **`{target}`** (chosen because {reason}).

{source}

> **How this notebook was made:** the analysis pipeline is automated. The code is fixed and every
> number and finding sentence below is computed from the data when the notebook runs, so the text
> cannot disagree with the results. The choice of target column is automatic and may differ from
> what the dataset's authors had in mind.

**Contents:** 1. Load and overview, 2. Data quality, 3. Distributions, 4. Relationships,
5. Target, 6. Models compared with cross-validation, 7. Final test, 8. Feature importance, 9. Summary
"""

C_SETUP = '''import warnings, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
SEED = 42
def md(text): display(Markdown(text))

FILE = __FILE__
TARGET = __TARGET__
paths = glob.glob("/kaggle/input/**/" + FILE, recursive=True) + glob.glob("**/" + FILE, recursive=True) + glob.glob(FILE)
assert paths, "data file not found: " + FILE
for enc in ("utf-8", "latin-1"):
    try:
        df = pd.read_csv(paths[0], low_memory=False, encoding=enc); break
    except UnicodeDecodeError:
        continue
df.columns = [str(c).strip() for c in df.columns]
df = df.dropna(axis=1, how="all")
for c in [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]:   # text columns that are really numbers
    conv = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    if conv.notna().mean() > 0.95 and df[c].notna().sum() > 0:
        df[c] = conv
n_rows, n_cols = df.shape
num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != TARGET]
cat_cols = [c for c in df.columns if c not in num_cols and c != TARGET and df[c].nunique() <= 50]
drop_cols = [c for c in df.columns if c not in num_cols + cat_cols + [TARGET]]
idlike = [c for c in num_cols if df[c].nunique() == n_rows and (df[c].is_monotonic_increasing or df[c].is_monotonic_decreasing)]
num_cols = [c for c in num_cols if c not in idlike]; drop_cols += idlike
md(f"The table has **{n_rows:,} rows** and **{n_cols} columns**: {len(num_cols)} numeric, {len(cat_cols)} categorical, "
   f"and {len(drop_cols)} left out of modelling because they are free text, identifiers or have more than 50 distinct values"
   + (f" (`{'`, `'.join(map(str, drop_cols[:8]))}`)." if drop_cols else "."))
df.head()'''

C_QUALITY = '''miss = (df.isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]
dups = int(df.duplicated().sum())
const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
if len(miss):
    fig, ax = plt.subplots(figsize=(8, 0.35 * min(len(miss), 15) + 1.5))
    miss.head(15)[::-1].plot.barh(ax=ax, color="#c44e52"); ax.set_xlabel("% missing"); ax.set_title("Columns with missing values")
    plt.tight_layout(); plt.show()
    md(f"**{len(miss)} of {n_cols} columns** {'has' if len(miss) == 1 else 'have'} missing values. The worst is `{miss.index[0]}` at **{miss.iloc[0]:.1f}%**.")
else:
    md("**No missing values** in any column.")
md(f"There are **{dups:,} fully duplicated rows** ({dups / n_rows:.2%}) and **{len(const)} constant columns**" + (f" (`{'`, `'.join(const)}`)." if const else "."))'''

C_DIST = '''cols = [c for c in num_cols if df[c].nunique() > 10][:12]
if cols:
    k = len(cols); rows = (k + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3 * rows)); axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        sns.histplot(df[c].dropna(), bins=40, ax=ax, color="#4c72b0"); ax.set_title(c, fontsize=10); ax.set_xlabel("")
    for ax in axes[k:]: ax.axis("off")
    plt.tight_layout(); plt.show()
    sk = df[cols].skew().sort_values(key=abs, ascending=False)
    heavy = [f"`{c}` ({v:+.1f})" for c, v in sk.items() if abs(v) > 1][:5]
    md("Strongly skewed columns (|skew| > 1): " + ", ".join(heavy) + "." if heavy else "No plotted numeric column is strongly skewed (|skew| > 1).")
else:
    md("No numeric column with more than 10 distinct values to plot.")'''

C_CAT = '''cols = cat_cols[:6]
if cols:
    k = len(cols); rows = (k + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(16, 3.4 * rows)); axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        vc = df[c].value_counts().head(8)
        sns.barplot(x=vc.values, y=vc.index.astype(str), ax=ax, color="#55a868"); ax.set_title(c, fontsize=10); ax.set_xlabel("rows")
    for ax in axes[k:]: ax.axis("off")
    plt.tight_layout(); plt.show()
    c0 = cols[0]; vc = df[c0].value_counts(normalize=True)
    md(f"In `{c0}`, the most common value is **{vc.index[0]}** with **{vc.iloc[0]:.1%}** of rows, across {df[c0].nunique()} distinct values.")
else:
    md("No categorical columns with 50 or fewer values.")'''

C_CORR = '''cc = [c for c in num_cols + ([TARGET] if pd.api.types.is_numeric_dtype(df[TARGET]) else [])][:15]
if len(cc) >= 3:
    corr = df[cc].corr()
    fig, ax = plt.subplots(figsize=(9, 7)); sns.heatmap(corr, cmap="coolwarm", center=0, annot=len(cc) <= 10, fmt=".2f", ax=ax)
    ax.set_title("Pearson correlation"); plt.tight_layout(); plt.show()
    pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().sort_values(key=abs, ascending=False).head(3)
    md("Strongest pairs: " + "; ".join(f"`{a}` and `{b}` ({v:+.2f})" for (a, b), v in pairs.items()) + "."
       + (" Pairs this strong carry overlapping information, so single-feature importance should be read with care." if abs(pairs.iloc[0]) > 0.7 else " No pair is above 0.7 in absolute value, so the columns are not simple copies of each other."))
else:
    md("Fewer than three numeric columns, so a correlation map would not say much.")'''

C_TARGET = '''y_all = df[TARGET]
IS_CLF = (not pd.api.types.is_numeric_dtype(y_all)) or y_all.nunique() <= 10
TASK = "classification" if IS_CLF else "regression"
fig, ax = plt.subplots(figsize=(7, 3.6))
if IS_CLF:
    vc = y_all.value_counts(); sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax, color="#8172b2"); ax.set_ylabel("rows")
else:
    sns.histplot(y_all, bins=40, ax=ax, color="#8172b2")
ax.set_title(f"Target: {TARGET}"); plt.tight_layout(); plt.show()
if IS_CLF:
    share = y_all.value_counts(normalize=True)
    md(f"`{TARGET}` has **{y_all.nunique()} classes**. The largest is **{share.index[0]}** at **{share.iloc[0]:.1%}**, "
       f"so a model that always guesses it would be right {share.iloc[0]:.1%} of the time. Any real model has to beat that.")
else:
    md(f"`{TARGET}` is numeric: median **{y_all.median():,.4g}**, mean **{y_all.mean():,.4g}**, from {y_all.min():,.4g} to {y_all.max():,.4g}.")
md(f"This is therefore a **{TASK}** problem.")'''

C_PREP = '''from sklearn.model_selection import train_test_split
data = df.dropna(subset=[TARGET]).copy()
if IS_CLF:
    keep = data[TARGET].value_counts(); keep = keep[keep >= 10].index
    removed = data[TARGET].nunique() - len(keep); data = data[data[TARGET].isin(keep)]
    if removed: md(f"Dropped {removed} very rare class(es) with fewer than 10 rows.")
features = num_cols + cat_cols
# leakage guard: a numeric feature almost perfectly tied to the target is usually a copy of it
leaky = []
if not IS_CLF:
    for c in num_cols:
        r = data[c].corr(data[TARGET])
        if pd.notna(r) and abs(r) > 0.98: leaky.append(c)
features = [c for c in features if c not in leaky]
num_f = [c for c in num_cols if c in features]; cat_f = [c for c in cat_cols if c in features]
if leaky: md(f"Removed as likely copies of the target (|correlation| > 0.98): `{'`, `'.join(leaky)}`.")
MAXN = 20000
if len(data) > MAXN:
    data = data.sample(MAXN, random_state=SEED); md(f"Using a random sample of **{MAXN:,}** rows to keep run time short.")
X, y = data[features], data[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y if IS_CLF else None)
md(f"**{len(X_tr):,} training rows**, **{len(X_te):,} test rows**, {len(features)} features "
   f"({len(num_f)} numeric, {len(cat_f)} categorical). The test rows stay untouched until section 7.")'''

C_MI = '''from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
Xm = X_tr.copy()
for c in num_f: Xm[c] = Xm[c].fillna(Xm[c].median())
for c in cat_f: Xm[c] = Xm[c].astype(str).astype("category").cat.codes
mi_fn = mutual_info_classif if IS_CLF else mutual_info_regression
mi = pd.Series(mi_fn(Xm, y_tr, discrete_features=[c in cat_f for c in Xm.columns], random_state=SEED), index=Xm.columns).sort_values(ascending=False)
top = mi.head(10)[::-1]
fig, ax = plt.subplots(figsize=(8, 4)); top.plot.barh(ax=ax, color="#dd8452"); ax.set_xlabel("mutual information with the target (training rows)")
ax.set_title("Which features carry the most information?"); plt.tight_layout(); plt.show()
md(f"Mutual information picks up any kind of dependence, not only straight lines. The most informative feature is **`{mi.index[0]}`**, followed by `{mi.index[1]}`" + (f" and `{mi.index[2]}`." if len(mi) > 2 else "."))'''

C_MODELS = '''from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_f),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))]), cat_f)])
if IS_CLF:
    zoo = {"Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
           "Logistic regression": LogisticRegression(max_iter=1000),
           "Random forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
           "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED)}
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED); scoring = {"score": "f1_macro"}; METRIC = "macro F1"
else:
    zoo = {"Baseline (mean)": DummyRegressor(),
           "Ridge regression": Ridge(),
           "Random forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
           "Gradient boosting": HistGradientBoostingRegressor(random_state=SEED)}
    cv = KFold(4, shuffle=True, random_state=SEED); scoring = {"score": "r2"}; METRIC = "R-squared"
rows = []
for name, mdl in zoo.items():
    r = cross_validate(Pipeline([("pre", pre), ("m", mdl)]), X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
    rows.append((name, r["test_score"].mean(), r["test_score"].std()))
res = pd.DataFrame(rows, columns=["model", "mean", "std"]).set_index("model")
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(res.index[::-1], res["mean"][::-1], xerr=res["std"][::-1], color="#4c72b0")
ax.set_xlabel(f"{METRIC} (4-fold cross-validation, training rows only)"); plt.tight_layout(); plt.show()
cand = res.drop(index=res.index[0]); best_name = cand["mean"].idxmax()
gain = res.loc[best_name, "mean"] - res.iloc[0]["mean"]
md(f"On the training rows, **{best_name}** scores best on {METRIC}: **{res.loc[best_name, 'mean']:.3f}** "
   f"(spread {res.loc[best_name, 'std']:.3f} across folds), against **{res.iloc[0]['mean']:.3f}** for the baseline, a gain of **{gain:+.3f}**. "
   "The model is chosen here, from cross-validation, never from the test rows.")
res.round(4)'''

C_TEST = '''from sklearn.metrics import f1_score, r2_score, mean_absolute_error, mean_squared_error, roc_auc_score, ConfusionMatrixDisplay, classification_report
best = Pipeline([("pre", pre), ("m", zoo[best_name])]).fit(X_tr, y_tr)
base = Pipeline([("pre", pre), ("m", zoo[res.index[0]])]).fit(X_tr, y_tr)
pred, bpred = best.predict(X_te), base.predict(X_te)
metric = (lambda a, b: f1_score(a, b, average="macro")) if IS_CLF else r2_score
score, bscore = metric(y_te, pred), metric(y_te, bpred)
rng = np.random.default_rng(SEED); yt = np.asarray(y_te); pr = np.asarray(pred); boots = []
for _ in range(500):
    i = rng.integers(0, len(yt), len(yt)); boots.append(metric(yt[i], pr[i]))
lo, hi = np.percentile(boots, [2.5, 97.5])
if IS_CLF:
    fig, ax = plt.subplots(figsize=(5.5, 5)); ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, colorbar=False, cmap="Blues", xticks_rotation=45)
    plt.tight_layout(); plt.show()
    extra = ""
    if y_te.nunique() == 2:
        auc = roc_auc_score(y_te, best.predict_proba(X_te)[:, 1]); extra = f" ROC AUC is **{auc:.3f}**."
    md(f"On the **{len(X_te):,} held-out rows**, {best_name} scores **{score:.3f}** on {METRIC} (95% bootstrap interval {lo:.3f} to {hi:.3f}); the baseline gets **{bscore:.3f}**.{extra}")
    print(classification_report(y_te, pred, zero_division=0))
else:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].scatter(y_te, pred, s=8, alpha=0.4, color="#4c72b0"); lim = [min(yt.min(), pr.min()), max(yt.max(), pr.max())]
    axes[0].plot(lim, lim, "r--", lw=1); axes[0].set_xlabel("actual"); axes[0].set_ylabel("predicted"); axes[0].set_title("Predicted vs actual (test rows)")
    sns.histplot(yt - pr, bins=40, ax=axes[1], color="#c44e52"); axes[1].set_title("Residuals (actual - predicted)"); plt.tight_layout(); plt.show()
    mae = mean_absolute_error(y_te, pred); rmse = mean_squared_error(y_te, pred) ** 0.5
    md(f"On the **{len(X_te):,} held-out rows**, {best_name} scores **{score:.3f}** on {METRIC} (95% bootstrap interval {lo:.3f} to {hi:.3f}); the baseline gets **{bscore:.3f}**. "
       f"The typical error is **{mae:,.4g}** (MAE) and **{rmse:,.4g}** (RMSE), on a target with median {y_all.median():,.4g}.")'''

C_PI = '''from sklearn.inspection import permutation_importance
idx = np.random.default_rng(SEED).choice(len(X_te), min(2000, len(X_te)), replace=False)
pi = permutation_importance(best, X_te.iloc[idx], y_te.iloc[idx], n_repeats=5, random_state=SEED, n_jobs=1,
                            scoring="f1_macro" if IS_CLF else "r2")
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False)
top = imp.head(10)[::-1]
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(top.index, top.values, xerr=pd.Series(pi.importances_std, index=X_te.columns)[top.index].values, color="#55a868")
ax.set_xlabel(f"drop in {METRIC} when the feature is shuffled"); ax.set_title("Permutation importance (test rows)"); plt.tight_layout(); plt.show()
md(f"Shuffling **`{imp.index[0]}`** hurts the model most (drop of {imp.iloc[0]:.3f}), then `{imp.index[1]}`" + (f" and `{imp.index[2]}`." if len(imp) > 2 else ".") +
   " Importance shows what the model relies on, not what causes the target.")'''

C_SUMMARY = '''lines = [
    f"- **Data:** {n_rows:,} rows, {n_cols} columns; {len(miss)} columns have missing values, {dups:,} duplicate rows.",
    f"- **Task:** {TASK} of `{TARGET}`.",
    f"- **Best model:** {best_name}, {METRIC} **{score:.3f}** on the held-out rows (95% interval {lo:.3f} to {hi:.3f}); baseline {abs(bscore) if abs(bscore) < 0.0005 else bscore:.3f}.",
    f"- **Most important features:** " + ", ".join(f"`{c}`" for c in imp.head(3).index) + ".",
]
if drop_cols: lines.append(f"- **Left out of modelling:** {len(drop_cols)} text, identifier or high-cardinality columns.")
if leaky: lines.append(f"- **Removed as target copies:** `{'`, `'.join(leaky)}`.")
md("\\n".join(lines))'''

LIMITS = """### Limits to keep in mind
- The target column was chosen automatically. If the dataset has a more meaningful target, the question here may not be the interesting one.
- The train/test split is random. If rows are related (same person, same place, same time), a grouped or time-based split would give lower and more honest scores.
- Models use default settings with no tuning, so the scores are a fair starting point, not a ceiling.
- Importance and correlation describe patterns in this data. They do not show cause and effect.

*Thanks for reading. If this helped, an upvote is appreciated. Questions and corrections are welcome in the comments.*
"""


def build(csv_path, title, ds_title, source, out, file_name=None, subtitle=None):
    df = read_csv_any(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    target, reason = pick_target(df)
    if target is None:
        raise SystemExit(f'No usable target in {csv_path}: {reason}')
    fname = file_name or Path(csv_path).name
    nb = nbf.v4.new_notebook()
    md_, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    setup = C_SETUP.replace('__FILE__', repr(fname)).replace('__TARGET__', repr(target))
    nb.cells = [
        md_(HEADER.format(title=title, subtitle=subtitle or f'Exploratory analysis and a predictive model for {ds_title}')),
        md_(INTRO.format(ds_title=ds_title, target=target, reason=reason, source=source)),
        md_('## 1. Load and overview'), code(setup),
        md_('## 2. Data quality'), code(C_QUALITY),
        md_('## 3. Distributions\nNumeric columns first, then categorical ones.'), code(C_DIST), code(C_CAT),
        md_('## 4. Relationships between columns'), code(C_CORR),
        md_('## 5. The target'), code(C_TARGET), code(C_PREP), code(C_MI),
        md_('## 6. Models compared with cross-validation\nA baseline that uses no features at all is included, so every real model has something honest to beat.'),
        code(C_MODELS),
        md_('## 7. Final test\nThe chosen model is scored once on rows it has never seen.'), code(C_TEST),
        md_('## 8. What does the model rely on?'), code(C_PI),
        md_('## 9. Summary'), code(C_SUMMARY), md_(LIMITS),
    ]
    nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
    nbf.write(nb, out)
    return target


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('csv'); ap.add_argument('--title', required=True); ap.add_argument('--ds-title', default=None)
    ap.add_argument('--source', default=''); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t = build(a.csv, a.title, a.ds_title or Path(a.csv).stem, a.source, a.out)
    print('target:', t)
