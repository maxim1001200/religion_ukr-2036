# Religion in Ukraine, 2036: believing, belonging, practice

Sociology homework (KSE): *what will religion in Europe look like in 2036?* Country: **Ukraine**.

| File | What it is |
|---|---|
| `MY_FORECAST.md` | My own forecast, written **before** using AI or the data (first commit, not edited) |
| `extract_ukraine.R` | Extracts Ukraine from the WVS Trend File (step 0) |
| `religion_2036.ipynb` | The system: cohort × wave tables, model, back-cast, forecast (same code as `religion_2036.py`) |
| `results/` | Tables (`.csv`) and charts (`.png`) |
| `SCENARIO.md` | One-page scenario for a general reader |
| `AI_log.md` | AI-use log |

## Data

WVS Trend File 1981–2022, v4.1 (Haerpfer et al. 2022, doi:10.14281/18241.27), downloaded free from
<https://www.worldvaluessurvey.org/WVSEVStrend.jsp>. This is the WVS half of the joint EVS/WVS (IVS) time series.
Ukraine has four WVS waves: **1996, 2006, 2011, 2020** (n = 6,600). The raw file is not in the repo because of its size and the conditions of use.

| Dimension | Variable | "Yes" = |
|---|---|---|
| Believing | F050 Believe in God | yes (not asked in 2006 → 3 waves) |
| Belonging | F025 Religious denomination | any denomination |
| Practice | F028 Attendance at religious services | once a month or more |

Weights: S017. Birth cohorts: decades (`<1930` … `1990–2002`).

## How to run

```bash
# put Trends_VS_1981_2022_Rds_v4_1_2.rds into data/
Rscript extract_ukraine.R             # -> data/ukraine_wvs.csv
jupyter nbconvert --to notebook --execute religion_2036.ipynb
```
Python packages: pandas, numpy, statsmodels, matplotlib.

## Method (short)

`logit P(yes) = period effect of the wave + cohort effect × birth decade`, a weighted logistic regression.

- **Forecast 2036:** the adult population of 2036 is built from the 2020 age structure (birth year = 2036 − age), with the cohort effect extrapolated to people born after 2002. The period level starts at 2020 and follows a random walk whose volatility comes from past wave-to-wave changes. 2,000 simulations combine bootstrap and period-shock uncertainty, and the result is reported as a median and an 80% range.
- **Back-cast (self-test):** train on earlier waves only, predict 2011 or 2020, compare with what was observed.

## Results

**Forecast for 2036** (`results/forecast_2036.csv`)

| | Observed 2020 | 2036 median | 80% range |
|---|---|---|---|
| Believing | 84% | 83% | 65–92% |
| Belonging* | 76–97% | 72–96% | 38–100% |
| Practice (monthly+) | 35% | 30% | 17–48% |

\* 21% of 2020 respondents did not answer the denomination question. The two numbers treat these as excluded or as "no denomination". An external check (Razumkov Centre, Oct 2020: 15.2% with no denomination) suggests about 85%.

**Back-cast** (`results/backcast.csv`, `results/fig2_backcast.png`)

| Target | Predicted (80% range) | Observed | Error | Hit? |
|---|---|---|---|---|
| Believing 2020 | 88 (76–94) | 84 | +3.9 | ✅ |
| Belonging 2011 | 72 (63–80) | 85 | −13.4 | ❌ |
| Belonging 2020 | 85 (66–93) | 97 | −12.0 | ❌ |
| Belonging 2020 (DK = no) | 84 (60–95) | 76 | +7.6 | ✅ |
| Practice 2011 | 21 (16–27) | 24 | −3.4 | ✅ |
| Practice 2020 | 23 (16–31) | 35 | −11.8 | ❌ |

The method does well for believing and for practice in 2011. It **under-predicts** whenever there was a strong religious revival (belonging 2011, practice 2020). The model assumes no trend in the period effect, and Ukraine's revival 1996–2020 was a trend. So the 2036 ranges for belonging and practice are, if anything, too low at the top end if the war-time revival continues.

## Key finding

Unlike Western Europe, change in Ukraine is driven by **period effects** (history), not by **cohort replacement**. Generational replacement alone would lower religiosity by only 1–5 percentage points by 2036 (`results/cohort_replacement_only.csv`).

See `SCENARIO.md` for the interpretation.
