# %% [markdown]
# # Religion in Ukraine, 2036: believing, belonging, practice
#
# **Data:** WVS Trend File 1981-2022 (v4.1), Ukraine (S003 = 804). Four WVS waves: 1996, 2006, 2011, 2020.
# Run `extract_ukraine.R` first to create `data/ukraine_wvs.csv`.
#
# | Dimension | Variable | Coded as 1 |
# |---|---|---|
# | Believing | F050 "Believe in God" | yes (not asked in 2006) |
# | Belonging | F025 religious denomination | any denomination (0 = none) |
# | Practice | F028 attendance at religious services | once a month or more often (codes 1-3) |
#
# All shares are weighted (S017). Respondents aged 18+.

# %%
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(2036)
OUT = Path("results"); OUT.mkdir(exist_ok=True)
TARGET = 2036
N_SIM = 2000

raw = pd.read_csv("data/ukraine_wvs.csv")
df = raw[(raw.X002 > 1900) & (raw.X003 >= 18)].copy()
df = df.rename(columns={"S020": "year", "X002": "birth", "X003": "age", "S017": "w"})

df["believe"] = np.where(df.F050.isin([0, 1]), df.F050, np.nan)
# belonging, version A: "don't know"/"no answer" excluded (upper bound)
df["belong"] = np.where(df.F025 >= 0, (df.F025 > 0).astype(float), np.nan)
# belonging, version B: "don't know"/"no answer" counted as NOT belonging (lower bound)
df["belong_lb"] = np.where(df.F025 >= 0, (df.F025 > 0).astype(float),
                           np.where(df.F025.isin([-1, -2]), 0.0, np.nan))
df["practice"] = np.where(df.F028 >= 1, df.F028.isin([1, 2, 3]).astype(float), np.nan)

bins = [1900, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2003]
labels = ["<1930", "1930s", "1940s", "1950s", "1960s", "1970s", "1980s", "1990-2002"]
df["cohort"] = pd.cut(df.birth, bins, right=False, labels=labels)

DIMS = {"believe": "Believing (believe in God)",
        "belong": "Belonging (has a denomination)",
        "practice": "Practice (attends monthly+)"}
print(df.groupby("year").size())

# %% [markdown]
# ## 1. The system: shares by birth cohort and by wave

# %%
def wshare(g, v):
    g = g.dropna(subset=[v])
    if len(g) == 0:
        return pd.Series({"share": np.nan, "n": 0})
    return pd.Series({"share": 100 * np.average(g[v], weights=g.w), "n": len(g)})

overall = []
for v in list(DIMS) + ["belong_lb"]:
    t = df.groupby("year").apply(wshare, v).reset_index()
    t["dimension"] = v
    overall.append(t)
overall = pd.concat(overall)
overall = overall[overall.n > 0]
overall.round(1).to_csv(OUT / "share_by_wave.csv", index=False)
print(overall.pivot(index="dimension", columns="year", values="share").round(1))

tables = {}
for v in DIMS:
    t = df.groupby(["cohort", "year"], observed=True).apply(wshare, v).reset_index()
    t = t[t.n >= 30]                       # hide cells with fewer than 30 respondents
    tables[v] = t
    wide = t.pivot(index="cohort", columns="year", values="share").round(1)
    wide.to_csv(OUT / f"cohort_by_wave_{v}.csv")
    print("\n", DIMS[v]); print(wide)

# %%
WAVE_COL = {1996: "C0", 2006: "C1", 2011: "C2", 2020: "C3"}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)
for ax, v in zip(axes, DIMS):
    t = tables[v]
    for yr, g in t.groupby("year"):
        ax.plot(g.cohort.astype(str), g.share, marker="o", label=str(int(yr)), color=WAVE_COL[int(yr)])
    ax.set_title(DIMS[v]); ax.set_xlabel("Birth cohort"); ax.set_ylabel("% of adults")
    ax.tick_params(axis="x", rotation=45); ax.grid(alpha=.3)
axes[1].legend(title="Wave")
fig.suptitle("Ukraine: religiosity by birth cohort in each WVS wave")
fig.tight_layout(); fig.savefig(OUT / "fig1_cohort_by_wave.png", dpi=150)

# %% [markdown]
# ## 2. Model
#
# For each dimension a weighted logistic regression:
#
# `logit P(yes) = a_wave + b * (birth_year - 1960)/10`
#
# * `b` = **cohort effect**: how much each newer generation differs (within the same wave).
# * `a_wave` = **period effect** of each wave (what happened to everybody: post-Soviet revival, 2014, war...).
#
# **Forecast for 2036**
# 1. *Cohort replacement:* the adult population of 2036 is built from the 2020 age structure
#    (birth year = 2036 - age). Cohorts born after 2002 are not in the data; their level is extrapolated with `b`.
# 2. *Period level:* starts from the last observed wave (2020) and moves as a **random walk**.
#    Its yearly volatility is estimated from how much `a_wave` moved between past waves.
# 3. 2,000 simulations combine (i) sampling uncertainty (bootstrap of respondents) and (ii) period shocks.
#    We report the median and an **80% range (10th-90th percentile)**.

# %%
def design(d):
    X = pd.get_dummies(d.year.astype(int), prefix="w", dtype=float)
    X["bc"] = (d.birth.values - 1960) / 10
    return X

def fit(d, v):
    d = d.dropna(subset=[v])
    X = design(d)
    m = sm.GLM(d[v].values, X.values, family=sm.families.Binomial(), var_weights=d.w.values).fit()
    params = pd.Series(m.params, index=X.columns)
    waves = sorted(d.year.unique())
    alphas = np.array([params[f"w_{int(y)}"] for y in waves])
    return params, waves, alphas

def rw_sigma(waves, alphas):
    """Yearly s.d. of the period random walk, from changes between consecutive waves."""
    if len(waves) < 2:
        return np.nan
    dy = np.diff(waves); da = np.diff(alphas)
    return np.sqrt(np.mean(da ** 2 / dy))

def boot(d):
    """Resample respondents within each wave."""
    return pd.concat([g.sample(len(g), replace=True, random_state=RNG.integers(1e9))
                      for _, g in d.groupby("year")])

def simulate(train, v, target_year, pop_birth, pop_w, n_sim=N_SIM, n_boot=200):
    """Return simulated population shares (%) for target_year."""
    sims = []
    p0, waves0, a0 = fit(train, v)
    sigma = rw_sigma(waves0, a0)
    bc = (pop_birth - 1960) / 10
    per_boot = n_sim // n_boot
    for _ in range(n_boot):
        p, waves, a = fit(boot(train), v)
        base = a[-1]                                   # last observed period level
        horizon = target_year - waves[-1]
        shocks = RNG.normal(0, sigma * np.sqrt(horizon), per_boot)
        for s in shocks:
            prob = 1 / (1 + np.exp(-(base + s + p["bc"] * bc)))
            sims.append(100 * np.average(prob, weights=pop_w))
    return np.array(sims), p0["bc"], sigma

def summarise(s):
    return {"median": np.median(s), "p10": np.percentile(s, 10), "p90": np.percentile(s, 90)}

# %% [markdown]
# ## 3. Self-test: back-cast past waves
#
# The model is trained only on waves *before* the target wave, then "predicts" the target wave
# using the real birth years of that wave's respondents. If the observed value falls inside the 80% range, the method is not overconfident.

# %%
back = []
tests = [("believe", 2020), ("belong", 2011), ("belong", 2020), ("belong_lb", 2020),
         ("practice", 2011), ("practice", 2020)]
for v, tgt in tests:
    train = df[df.year < tgt].dropna(subset=[v])
    if train.year.nunique() < 2:
        continue
    test = df[df.year == tgt].dropna(subset=[v])
    sims, b, sig = simulate(train, v, tgt, test.birth.values, test.w.values, n_sim=1000, n_boot=100)
    s = summarise(sims)
    obs = 100 * np.average(test[v], weights=test.w)
    back.append({"dimension": v, "target_wave": tgt,
                 "trained_on": ", ".join(str(int(y)) for y in sorted(train.year.unique())),
                 "predicted": s["median"], "range_low": s["p10"], "range_high": s["p90"],
                 "observed": obs, "error_pp": s["median"] - obs,
                 "inside_range": s["p10"] <= obs <= s["p90"]})
back = pd.DataFrame(back)
back.round(1).to_csv(OUT / "backcast.csv", index=False)
back.round(1)

# %%
fig, ax = plt.subplots(figsize=(9, 4.5))
lab = back.dimension + " " + back.target_wave.astype(str)
y = np.arange(len(back))
ax.errorbar(back.predicted, y, xerr=[back.predicted - back.range_low, back.range_high - back.predicted],
            fmt="o", capsize=4, label="back-cast (median, 80% range)")
ax.scatter(back.observed, y, marker="x", s=80, color="red", zorder=3, label="observed")
ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlabel("% of adults"); ax.grid(alpha=.3)
ax.legend(); ax.set_title("Back-cast: predicted vs observed waves")
fig.tight_layout(); fig.savefig(OUT / "fig2_backcast.png", dpi=150)

# %% [markdown]
# ## 4. Forecast for 2036

# %%
pop = df[df.year == 2020]
pop_birth_2036 = TARGET - pop.age.values      # 2020 age structure, moved to 2036
pop_w = pop.w.values

fc, sims_all = [], {}
for v in list(DIMS) + ["belong_lb"]:
    sims, b, sig = simulate(df.dropna(subset=[v]), v, TARGET, pop_birth_2036, pop_w)
    sims_all[v] = sims
    last = overall[(overall.dimension == v)].sort_values("year").iloc[-1]
    s = summarise(sims)
    fc.append({"dimension": v, "observed_2020": last.share, "forecast_2036_median": s["median"],
               "range_80_low": s["p10"], "range_80_high": s["p90"],
               "cohort_effect_b_per_decade": b, "period_volatility_per_year": sig})
fc = pd.DataFrame(fc)
fc.round(2).to_csv(OUT / "forecast_2036.csv", index=False)
fc.round(1)

# %% [markdown]
# **Belonging** has a data problem in 2020: 21% of respondents answered "don't know" / "no answer" to the denomination question
# (in 2011: 0%). Excluding them gives 97% belonging (implausible: Razumkov Centre, Oct 2020: 15.2% say they belong to no denomination,
# i.e. ~85% belong). Counting them as "not belonging" gives 76%. The truth lies between, so the final belonging range is the
# **union** of the two versions.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, v in zip(axes, DIMS):
    o = overall[overall.dimension == v]
    ax.plot(o.year, o.share, "o-", color="black", label="observed (WVS)")
    if v == "belong":
        o2 = overall[overall.dimension == "belong_lb"]
        ax.plot(o2.year, o2.share, "o--", color="grey", label="observed, DK = not belonging")
        lo = min(fc.set_index("dimension").loc[["belong", "belong_lb"], "range_80_low"])
        hi = max(fc.set_index("dimension").loc[["belong", "belong_lb"], "range_80_high"])
        med = np.median(np.concatenate([sims_all["belong"], sims_all["belong_lb"]]))
    else:
        r = fc.set_index("dimension").loc[v]
        lo, hi, med = r.range_80_low, r.range_80_high, r.forecast_2036_median
    ax.errorbar([TARGET], [med], yerr=[[med - lo], [hi - med]], fmt="s", color="C3", capsize=6,
                label="2036 forecast (80% range)")
    ax.set_title(DIMS[v]); ax.set_xlim(1993, 2039); ax.set_ylim(0, 100); ax.grid(alpha=.3)
    ax.set_ylabel("% of adults")
axes[0].legend(loc="lower left", fontsize=8); axes[1].legend(loc="lower left", fontsize=8)
fig.suptitle("Ukraine: observed religiosity 1996-2020 and forecast for 2036")
fig.tight_layout(); fig.savefig(OUT / "fig3_forecast_2036.png", dpi=150)

# %% [markdown]
# ## 5. How much of the change is generational?
# Pure cohort replacement: hold the period level at 2020 (no shocks) and only replace the population.

# %%
rows = []
for v in list(DIMS) + ["belong_lb"]:
    d = df.dropna(subset=[v])
    p, waves, a = fit(d, v)
    def pred(births):
        return 100 * np.average(1 / (1 + np.exp(-(a[-1] + p["bc"] * (births - 1960) / 10))), weights=pop_w)
    rows.append({"dimension": v, "model_2020": pred(2020 - pop.age.values),
                 "cohort_replacement_only_2036": pred(pop_birth_2036)})
repl = pd.DataFrame(rows); repl["change_pp"] = repl.cohort_replacement_only_2036 - repl.model_2020
repl.round(1).to_csv(OUT / "cohort_replacement_only.csv", index=False)
repl.round(1)
