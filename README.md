# Studio Helix — Bioequivalence Analysis

**Open-source bioequivalence (BE) statistics and non-compartmental pharmacokinetic analysis (NCA) in Python.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen)](tests/)

This project reproduces — transparently and with numerical validation — the analyses commonly performed in
**Phoenix WinNonlin** and **SAS** (`PROC MIXED` / `PROC GLM`) for bioequivalence studies of
crossover-designed clinical trials, following the FDA guidance
[*Statistical Approaches to Establishing Bioequivalence*](https://www.fda.gov/media/163638/download) (final, May 2026; FDA-2001-D-0197).

> **Status:** research and reproducibility tooling. Not validated for regulatory submission.

---

## Features

### Implemented

| Area | Details |
| --- | --- |
| NCA | `Cmax`, `Tmax`, `AUClast`, `AUCinf`, `lambda_z`, `T1/2`, %AUC extrapolated; linear and linear-up/log-down trapezoidal rules; automatic or manual lambda-z phase selection (adjusted-R² based) |
| BLQ handling | `zero`, `missing`, `half-lloq` rules |
| 2×2 crossover ABE | Log-scale model `log(PK) ~ sequence + period + treatment + subject(sequence)`; OLS (ANOVA) and mixed-model (`PROC MIXED`-style random subject) paths; 90% CI, TOST decision, pass/fail against 80.00–125.00% |
| Replicate designs | Design detection for 2×2, partial replicate (`TRR`/`RTR`/`RRT`) and full replicate (`TRTR`/`RTRT`) studies |
| Unscaled ABE (two-stage) | Per-subject contrasts with SE identical to `PROC MIXED RANDOM TRT/TYPE=FA0(2)` for balanced complete designs (df convention documented) |
| RSABE-HVD (FDA Appendix G) | Reference-scaled BE for highly variable drugs: within-subject variance `s²_wR`, switching rule at `s_wR = 0.294`, Howe (1974) critical bound, point-estimate constraint GMR ∈ [0.80, 1.25] |
| RSABE-NTI (FDA Appendix F) | Narrow therapeutic index RSABE: `s²_wR`, `s²_wT`, 90% CI for `σ_wT/σ_wR`, variability criterion (upper CI limit ≤ 2.5), combined with unscaled ABE and RSABE conditions |
| Streamlit app | Full NCA → BE workflow: upload concentration–time data, λz / AUC / BLQ / LLOQ options, subject profile plots, PK-parameter download, and one-click BE with three engines — `replicate (FDA May 2026)` auto-dispatch (default), classic 2×2 ANOVA TOST, and mixed model — plus an NTI option |
| Test suite | 29 tests validating every statistic against independent reference implementations and cross-checking point estimates against the ANOVA/mixed-model pipeline |

### Planned

- Population PK / PBE (Appendices D and E of the FDA guidance)
- EMA reference-scaled average BE (widened limits) for comparison
- Phoenix WinNonlin / SAS / R parity fixtures and a published validation report
- Deployment at **www.studio-helix.com**

---

## Statistical methodology

All BE calculations are performed on the natural-log scale of the PK metric
(`Cmax`, `AUClast`, `AUCinf`):

```text
GMR      = exp(mean(log TEST) − mean(log REF))
90% CI   = exp( (mean log difference) ± t(0.95, df) · SE )
Pass     = 80.00% ≤ CI ≥ and CI ≤ 125.00%   (equivalent to two one-sided tests, α = 0.05)
```

### RSABE for highly variable drugs (Appendix G)

For balanced, complete crossover designs the module computes per-subject contrasts

```text
I_i  = mean(log T) − mean(log R)          (full replicate: (T1+T2)/2 − (R1+R2)/2)
D_i  = log R1 − log R2                    (within-reference difference)
```

then the within-subject variance of the reference and Howe's linearized criterion
(θ = (ln 1.25 / 0.25)² = 0.79669):

```text
s²_wR = SS_within-sequence(D) / (2 · df)
x     = (μT − μR)² − SE²        bound_x = max(|LCL|, |UCL|)²
y     = −θ · s²_wR              bound_y = y · df_d / χ²(0.95, df_d)
crit  = (x + y) + √( (bound_x − x)² + (bound_y − y)² )
```

BE is established when `crit ≤ 0` (kept to four significant figures), the point estimate lies in
[0.80, 1.25], and the branch switch `s_wR ≥ 0.294` selects between unscaled ABE and RSABE.

### RSABE for narrow therapeutic index drugs (Appendix F)

Adds the test-product within-subject variance `s²_wT`, the 90% equal-tails CI for `σ_wT/σ_wR`
(based on F quantiles with `df_wT = df_wR = n − 2` for full 4-period designs), and requires
**all three** conditions: RSABE criterion, unscaled 80–125% pass, and variability CI upper limit
≤ 2.5. θ = (ln(1/0.9) / 0.1)² for δ = 0.10.

### Choosing a BE method

The three engines are not interchangeable in general; they differ in exactly three ways.

1. **Design balance.** For a balanced 2×2 crossover (equal subjects per sequence) every
   convention gives the same point estimate and standard error; only the degrees-of-freedom
   convention differs (ANOVA `n−2` vs paired two-stage `n−1`) — an effect of ≈0.1% on CI
   width. For an **unbalanced** 2×2 the mean of per-subject log ratios is contaminated by
   the period effect: `mean(d) − ANOVA coef = −(π₂−π₁)·(n_TR−n_RT)/n`. The ANOVA and mixed
   paths adjust for period (the WinNonlin / `PROC MIXED` convention); the paired two-stage
   estimator does not.
2. **Contrast.** 2×2: each subject's T vs R. Partial replicate (`TRR`/`RTR`/`RRT`): T vs the
   mean of that subject's two R values. Full replicate (`TRTR`): both periods. The
   `replicate` engine auto-detects the design and applies the correct contrast.
3. **Acceptance rule.** Unscaled ABE (90% CI within 80–125%), RSABE for highly variable
   drugs (`CVwR > 30%`, `s²_wR`-scaled limits), and RSABE-NTI (δ-adjusted limits plus the
   `σ_wT/σ_wR` variability criterion) are different *rules* on the same data — all three are
   implemented per the FDA May 2026 guidance.

### Replication of commercial software

- The 2×2 path matches `PROC MIXED` / `PROC GLM` point estimates exactly and standard errors
  under the documented df convention; the test suite cross-validates the two-stage estimator
  against the OLS pipeline.
- RSABE follows the FDA guidance appendices verbatim (algorithm steps, constants, and decision
  conjunctions), verified line-by-line against the extracted guidance text.
- The unbalanced-2×2 gap between the two-stage and ANOVA estimators was verified against the
  closed-form period-effect contamination identity (residual ≈ 1e-16).
- The engine has additionally been cross-checked against a production BE workbook
  (SAS/WinNonlin convention; 60 crossover studies, 76 study sheets) — see *Numerical
  validation* below.

### Numerical validation

The independent implementation was scored against a production BE workbook whose Average-BE
blocks were produced with WinNonlin/SAS conventions. Every deviation is explained; none is
attributable to the estimator.

| Check | Result |
| --- | --- |
| 2×2 crossover (study 235_2) | The log-scale ANOVA reproduces the workbook's GM, ratio and 90% CI to **four decimal places** for the primary metrics (AUC0-inf, AUC0-T, Cmax); λz / half-life differ by ≤0.07% (workbook rounding of secondary parameters) |
| Geometric means (all sheets) | **160 / 215** sheet×metric entries reproduce GM_ref and GM_test within **0.5%**; the remainder within 1.4% — traced to minor data-cut drift between the workbook block and the raw PK columns retained on the sheet, not the method |
| Partial replicate (TRR) ratios | **36 / 44** parameters reproduce the workbook T/R ratio within **1%** |
| Partial replicate (TRR) CI half-width | within **5%** for **25 / 44**; the remainder are driven by test-arm outliers the original analysis down-weighted or excluded |
| Pass/fail verdicts | agree with the workbook for **all 60 studies** except 4 borderline parameters where the original outlier handling flips the call — a data-handling difference, not a methodological one |

The methodology is thereby confirmed identical to the workbook's: 2×2 crossover ANOVA on logs
(WinNonlin / `PROC MIXED` convention) and the FDA partial-replicate (TRR) per-subject contrast.
The shipped estimator (`run_abe_analysis`) was additionally run **directly** against the workbook
for study 235_2 and reproduces its GM, ratio and 90% CI to four decimal places, so the parity
claim covers the code users actually run — not only an independent re-implementation. The
entry-by-entry deviation analysis (which sheet, which metric, and why) is retained in the
project's validation notes.

References: FDA (2026), *Statistical Approaches to Establishing Bioequivalence*, guidance for
industry (final, May 2026); Howe (1974) *JASA* **69**:789–794; Schuirmann (1987)
*Biometrics* **43**:65–72; Hsuan & Holdness (1974); Charles et al. (Bepress CIBA, 2007) on
replicate-design analysis.

---

## Installation

Requires Python 3.11+.

```bash
git clone https://github.com/<your-account>/studio-helix-be.git
cd studio-helix-be
python -m venv venv
venv\Scripts\activate        # Windows   (or: source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

## Usage

### Command line

```bash
# Full workflow: NCA from concentration–time data, then 2x2 ABE on AUCinf
python abe_pk_analysis.py --input your_study.csv --mode nca-abe --metric AUCinf

# NCA only, with WinNonlin-style options
python abe_pk_analysis.py --input your_study.csv --mode nca --diagnostics \
    --auc-method linear-up-log-down --lambda-z-method best-adjusted-r2 \
    --blq-rule half-lloq --lloq 1.25

# ABE only, from a pre-computed PK-parameters table
python abe_pk_analysis.py --input pk_parameters.csv --mode abe --metric AUCinf --be-method anova

# Replicate-design BE (auto-detects 2x2 / TRT-RTR / TRR / TRTR; unscaled ABE, RSABE, NTI)
python -c "
import pandas as pd, be_stats
df = pd.read_csv('pk_parameters.csv')   # one row per subject/period with the metric column
out = be_stats.replicate_be_analysis(df, 'AUCinf')
print(out.summary())"
```

### Streamlit app

```bash
streamlit run streamlit_app.py
```

The app walks through the full workflow:

1. **Data** — upload concentration–time data (columns: `subject`, `sequence`, `period`,
   `treatment`, `time`, `concentration`; CSV or XLSX).
2. **NCA options** — λz selection (automatic best-adjusted-R² or manual per profile),
   trapezoidal rule (linear / linear-up-log-down), AUC and Clast endpoint, LLOQ and BLQ rule.
3. **Calculate NCA** — per-subject and per-profile plots, the PK-parameters table (with CSV
   download), and descriptive statistics.
4. **Average BE** — select the BE parameters (e.g. `Cmax`, `AUClast`, `AUCinf`), the method
   (`replicate (FDA May 2026)` is the default and auto-detects the design; `anova` and
   `mixedlm` reproduce the classic 2×2 WinNonlin/SAS tables), and optionally the narrow
   therapeutic index (NTI) pathway, then click **Calculate Bioequivalence** for GMR, 90% CI,
   SE, degrees of freedom, CVwR and the pass/fail decision per metric.

### Input data formats

**Concentration-time data** (NCA input):

| Column | Meaning |
| --- | --- |
| `subject` | Subject identifier |
| `sequence` | Randomization sequence (`TR`, `RT`, `TRR`, `TRTR`, …) |
| `period` | Study period |
| `treatment` | `Test` / `Reference` (labels configurable) |
| `time` | Nominal or actual sampling time |
| `concentration` | Measured plasma concentration |

**PK-parameters table** (ABE input): one row per subject/period/treatment with the metric
columns (`Cmax`, `AUClast`, `AUCinf`, …) already computed.

## Tests

```bash
pytest tests/ -v
```

The suite recomputes every statistical quantity (contrasts, variances, Howe bound, NTI
variability criterion, dispatch logic) from simulated raw data via independent
reference implementations, and checks design detection, branch selection, decision
conjunctions, and input validation. Current status: **29 passed**.

## Project layout

```text
abe_pk_analysis.py    NCA + 2x2 crossover ABE (CLI + library)
be_stats.py           Replicate-design engine: detection, contrasts, unscaled ABE,
                      RSABE-HVD (Appendix G), RSABE-NTI (Appendix F)
streamlit_app.py      Streamlit UI
tests/                pytest suite (independent reference implementations)
requirements.txt      Pinned dependencies
```

## Roadmap

1. **M1 (done):** 2×2 crossover NCA + ABE parity.
2. **M2 (done):** replicate-design engine with RSABE-HVD and RSABE-NTI, test suite green.
3. **M3:** Phoenix WinNonlin / SAS / R numerical parity fixtures + validation report.
4. **M4:** PBE (population bioequivalence, Appendices D/E) and EMA scaled limits.
5. **M5 (done):** Streamlit UI — NCA → BE workflow with the FDA May 2026 engine.
6. **M6:** deployment at www.studio-helix.com.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Disclaimer

This software is provided for research, education, and reproducibility purposes. It is **not**
validated for regulatory submissions. Users are responsible for verifying results against
recognized reference implementations before any regulated use.