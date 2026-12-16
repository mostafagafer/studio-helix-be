"""
be_stats.py — Bioequivalence statistics for replicate crossover designs.

Implements the methodology of the FDA guidance
"Statistical Approaches to Establishing Bioequivalence — Guidance for Industry"
(CDER, May 2026, replaces the February 2001 guidance), specifically:

  * Appendix C  — unscaled average BE for replicate crossover designs
                  (two-stage within-subject estimator, algebraically equivalent
                  to PROC MIXED RANDOM TRT/TYPE=FA0(2) SUB=SUBJ for balanced,
                  complete designs; see module notes below)
  * Appendix F  — RSABE for narrow therapeutic index (NTI) drugs, including
                  the sigma_wT / sigma_wR variability criterion (delta = 2.5)
  * Appendix G  — RSABE for highly variable drugs (HVD) with mixed scaling
                  (switch at s_wR = 0.294; point-estimate constraint GMR in
                  [0.80, 1.25] when the RSABE branch is used)

Notation follows the guidance:
  * All analyses are on the natural-log scale of the PK metric.
  * I_ij  — per-subject treatment contrast ("I" = test-vs-reference difference)
  * D_ij  — per-subject reference difference ("D" = within-subject reference
            contrast used for sigma_wR)
  * m     — number of sequences (3 for partial replicate, 2 for full replicate)
  * n     — total number of subjects
  * s_wR^2 = sum_i sum_j (D_ij - D_i.bar(sequence))^2 / (2 (n - m))
  * x     — estimate^2 - stderr^2  (unbiased estimator of (mu_T - mu_R)^2)
  * boundx = (max(|LCL|, |UCL|))^2 from the 90% CI of the I-analysis
  * theta = ((ln Delta) / sigma_w0)^2   [HVD: ln(1.25)/0.25; NTI: ln(1/0.9)/0.1]
  * y     = -theta * s_wR^2
  * boundy = y * dfd / chi2.ppf(0.95, dfd)
  * critbound = (x + y) + sqrt((boundx - x)^2 + (boundy - y)^2)
  * RSABE supported for the endpoint iff critbound <= 0 (Howe's approximation;
    the guidance requires comparing with at least 4 significant figures).

Design support
  * "partial_replicate"       — 3-period, 3-sequence TRR / RTR / RRT
  * "full_replicate_4period"  — 4-period, 2-sequence TRTR / RTRT
  * "full_replicate_3period"  — 3-period, 2-sequence TRT / RTR (unscaled ABE
                                only; sigma_wR is not estimable from within-
                                subject reference replicates, so RSABE is not
                                applicable)
  * "2x2"                     — detected and routed to the two-stage estimator
                                for convenience; the dedicated 2x2 pipeline in
                                abe_pk_analysis.py remains the primary path.

Two-stage equivalence note (Appendix C)
  For balanced, complete crossover designs the treatment LS-mean difference of
  PROC MIXED with RANDOM TRT/TYPE=FA0(2) SUB=SUBJ + REPEATED/GRP=TRT equals the
  mean of per-subject (mean Test - mean Reference) differences, and its model
  variance equals Var(d_i)/n where d_i is that per-subject difference. This
  module therefore reports point estimates and standard errors identical to the
  SAS model; the residual degrees of freedom follow the classical two-stage
  convention (df = n - 1) rather than Satterthwaite, which affects only the
  t-multiplier of the confidence interval. This is documented as a known,
  quantified approximation.

References
  FDA (2026). Statistical Approaches to Establishing Bioequivalence.
  Howe (1974). JASA 69(347):789-794.
  Schuirmann (1987). Biometrics 43(1):65-72.
  Westlake (1981); Schall & Luus (1993); Ting (1990) — as cited by the guidance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Regulatory constants (exact values from the May 2026 guidance)
# ----------------------------------------------------------------------------

FDA_LOWER = 0.80            # unscaled ABE lower limit (ratio scale)
FDA_UPPER = 1.25            # unscaled ABE upper limit (ratio scale)
HVD_CV_THRESHOLD = 30.0     # within-subject CV (%) defining a highly variable drug
HVD_SW_THRESHOLD = 0.294    # mixed-scaling switch on s_wR (log scale)
NTI_DELTA = 1.0 / 0.9       # NTI acceptance delta
NTI_SW0 = 0.1               # NTI reference within-subject SD constant
HVD_SW0 = 0.25              # HVD reference within-subject SD constant
NTI_VARIABILITY_LIMIT = 2.5 # upper limit of 90% CI for sigma_wT / sigma_wR (delta)

#: theta for HVD RSABE: (ln(1.25)/0.25)^2
THETA_HVD = (math.log(FDA_UPPER) / HVD_SW0) ** 2
#: theta for NTI RSABE: (ln(1/0.9)/0.1)^2
THETA_NTIS = (math.log(NTI_DELTA) / NTI_SW0) ** 2

DESIGN_2X2 = "2x2"
DESIGN_PARTIAL = "partial_replicate"
DESIGN_FULL4 = "full_replicate_4period"
DESIGN_FULL3 = "full_replicate_3period"
DESIGN_UNKNOWN = "unknown"


# ----------------------------------------------------------------------------
# Design detection
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class DesignInfo:
    """Structural description of a crossover design."""

    kind: str
    sequences: tuple
    n_periods: int
    n_subjects: int
    n_sequences: int
    balanced: bool

    @property
    def m(self) -> int:
        """Number of sequences (guidance symbol m)."""
        return self.n_sequences


def _normalize_treatment(value: str) -> str:
    v = str(value).strip().upper()
    if v.startswith("T") and not v.startswith("TR"):
        return "T"
    if v in {"T", "TEST", "TREATMENT"}:
        return "T"
    if v in {"R", "REF", "REFERENCE", "CONTROL", "C"}:
        return "R"
    # single-letter labels: anything starting with T -> T, else R
    return "T" if v.startswith("T") else "R"


def detect_design(
    df: pd.DataFrame,
    subject: str = "subject",
    sequence: str = "sequence",
    period: str = "period",
    treatment: str = "treatment",
) -> DesignInfo:
    """Detect the crossover structure of a study-period level dataset.

    Parameters
    ----------
    df : columns ``subject``, ``sequence``, ``period``, ``treatment``
         (one row per subject x period observation).

    Returns
    -------
    DesignInfo with ``kind`` in {"2x2", "partial_replicate",
    "full_replicate_4period", "full_replicate_3period", "unknown"}.
    """
    required = {subject, sequence, period, treatment}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    work = df[[subject, sequence, period, treatment]].copy()
    work[treatment] = work[treatment].map(_normalize_treatment)
    work[period] = pd.to_numeric(work[period], errors="coerce")
    if work[period].isna().any():
        raise ValueError("period column must be numeric")

    sequences = tuple(sorted(work[sequence].unique(), key=str))
    n_subjects = work[subject].nunique()
    n_periods = int(work[period].nunique())
    n_sequences = len(sequences)

    # treatment multiset per sequence (should be constant within a sequence)
    seq_patterns: dict = {}
    balanced = True
    obs_per_subject = work.groupby(subject).size()
    if obs_per_subject.nunique() != 1:
        balanced = False
    for seq, grp in work.groupby(sequence):
        pats = set()
        for _, sgrp in grp.groupby(subject):
            ordered = sgrp.sort_values(period)[treatment].tolist()
            pats.add(tuple(ordered))
        seq_patterns[seq] = pats

    kind = DESIGN_UNKNOWN
    if balanced and n_sequences == 2 and n_periods == 2:
        pats = set().union(*seq_patterns.values())
        if pats == {("T", "R"), ("R", "T")}:
            kind = DESIGN_2X2
    elif balanced and n_sequences == 3 and n_periods == 3:
        # partial replicate: every subject has exactly 1 T and 2 R; the three
        # sequence patterns are the distinct arrangements TRR / RTR / RRT
        ok = True
        flat = set()
        for pats in seq_patterns.values():
            for p in pats:
                flat.add(p)
                if sorted(p) != ["R", "R", "T"]:
                    ok = False
        if ok and len(flat) == 3:
            kind = DESIGN_PARTIAL
    elif balanced and n_sequences == 2 and n_periods == 4:
        flat = set().union(*seq_patterns.values())
        ok = all(sorted(p) == ["R", "R", "T", "T"] for p in flat)
        # require the alternating "four-way" patterns (TRTR / RTRT or their
        # period-reversals); a non-alternating arrangement is not the guidance
        # design and is flagged unknown.
        if ok and flat == {("T", "R", "T", "R"), ("R", "T", "R", "T")}:
            kind = DESIGN_FULL4
    elif balanced and n_sequences == 2 and n_periods == 3:
        flat = set().union(*seq_patterns.values())
        if flat == {("T", "R", "T"), ("R", "T", "R")}:
            kind = DESIGN_FULL3

    return DesignInfo(
        kind=kind,
        sequences=sequences,
        n_periods=n_periods,
        n_subjects=n_subjects,
        n_sequences=n_sequences,
        balanced=balanced,
    )


# ----------------------------------------------------------------------------
# Per-subject contrasts (Appendices F & G)
# ----------------------------------------------------------------------------

@dataclass
class SubjectContrasts:
    """Per-subject derived quantities on the log scale."""

    table: pd.DataFrame          # index=subject; cols: sequence, nT, nR, I, D, Tdiff, d
    design: DesignInfo
    metric: str
    test_label: str
    reference_label: str


def per_subject_contrasts(
    df: pd.DataFrame,
    metric: str,
    design: Optional[DesignInfo] = None,
    subject: str = "subject",
    sequence: str = "sequence",
    period: str = "period",
    treatment: str = "treatment",
    test_label: str = "Test",
    reference_label: str = "Reference",
) -> SubjectContrasts:
    """Compute I, D (and Tdiff) per subject for a replicate design.

    ``metric`` column holds the PK parameter on its original scale; values are
    log-transformed here. Observations are ordered by period within subject;
    R1/R2 (T1/T2) are the first/second reference (test) observations in that
    order, exactly as the guidance SAS recipes assign them.
    """
    if design is None:
        design = detect_design(df, subject, sequence, period, treatment)
    if design.kind == DESIGN_UNKNOWN:
        raise ValueError(
            "unrecognized crossover structure; expected 2x2, TRR/RTR/RRT, "
            "TRTR/RTRT or TRT/RTR (got sequences "
            f"{design.sequences}, {design.n_periods} periods)"
        )
    if not design.balanced:
        raise ValueError("design is not balanced (subjects have unequal observation counts)")

    work = df.copy()
    work["_t"] = work[treatment].map(_normalize_treatment)
    if metric not in work.columns:
        raise ValueError(f"metric column '{metric}' not found")
    vals = pd.to_numeric(work[metric], errors="coerce")
    if (vals <= 0).any():
        bad = work.loc[vals <= 0, subject].unique()
        raise ValueError(f"non-positive '{metric}' values for subjects: {bad}")
    work["_y"] = np.log(vals)
    work["_p"] = pd.to_numeric(work[period], errors="coerce")
    work = work.sort_values([subject, "_p"])

    rows = []
    for subj, grp in work.groupby(subject, sort=True):
        tvals = grp.loc[grp["_t"] == "T", "_y"].tolist()
        rvals = grp.loc[grp["_t"] == "R", "_y"].tolist()
        seq = str(grp[sequence].iloc[0])
        nT, nR = len(tvals), len(rvals)
        d = float(np.mean(tvals) - np.mean(rvals))
        I = D = Tdiff = math.nan
        if design.kind == DESIGN_PARTIAL:
            if nT != 1 or nR != 2:
                raise ValueError(f"subject {subj}: expected 1 T and 2 R observations")
            I = tvals[0] - (rvals[0] + rvals[1]) / 2.0
            D = rvals[0] - rvals[1]
        elif design.kind == DESIGN_FULL4:
            if nT != 2 or nR != 2:
                raise ValueError(f"subject {subj}: expected 2 T and 2 R observations")
            I = (tvals[0] + tvals[1]) / 2.0 - (rvals[0] + rvals[1]) / 2.0
            D = rvals[0] - rvals[1]
            Tdiff = tvals[0] - tvals[1]
        elif design.kind in (DESIGN_2X2, DESIGN_FULL3):
            d = float(np.mean(tvals) - np.mean(rvals))
        rows.append(
            {
                "subject": subj,
                "sequence": seq,
                "nT": nT,
                "nR": nR,
                "I": I,
                "D": D,
                "Tdiff": Tdiff,
                "d": d,
            }
        )
    table = pd.DataFrame(rows).set_index("subject")
    return SubjectContrasts(table=table, design=design, metric=metric,
                            test_label=test_label, reference_label=reference_label)


# ----------------------------------------------------------------------------
# Small shared estimators
# ----------------------------------------------------------------------------

def _within_sequence_ss(values: np.ndarray, sequences: np.ndarray) -> tuple[float, int]:
    """SS within sequence groups and its degrees of freedom (n - n_seq)."""
    values = np.asarray(values, dtype=float)
    sequences = np.asarray(sequences)
    ss = 0.0
    for _, grp in pd.Series(values).groupby(pd.Series(sequences)):
        ss += float(((grp - grp.mean()) ** 2).sum())
    return ss, len(values) - pd.Series(sequences).nunique()


def _t95(df: float) -> float:
    """Two-sided 90% CI t-multiplier (one-sided alpha = 0.05)."""
    return float(stats.t.ppf(0.95, df))


# ----------------------------------------------------------------------------
# Unscaled average BE (Appendix C context, two-stage estimator)
# ----------------------------------------------------------------------------

@dataclass
class UnscaledABEResult:
    metric: str
    design: str
    n_subjects: int
    gmr: float                 # geometric mean ratio T/R
    log_diff: float            # mean per-subject log difference
    stderr: float              # sd(d)/sqrt(n)
    ci_lower: float            # ratio scale
    ci_upper: float
    df: int
    passed: bool               # 90% CI within [0.80, 1.25]
    point_within: bool         # GMR point estimate within [0.80, 1.25]

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"{self.metric} [{self.design}, n={self.n_subjects}]: "
            f"GMR={self.gmr:.4f}, 90% CI=[{self.ci_lower:.4f}, {self.ci_upper:.4f}], "
            f"df={self.df}, SE(log)={self.stderr:.6f} -> {verdict}"
        )


def unscaled_abe(
    contrasts: SubjectContrasts,
) -> UnscaledABEResult:
    """Two-stage unscaled average BE on per-subject log differences ``d``.

    Point estimate and standard error coincide with the PROC MIXED
    (RANDOM TRT/TYPE=FA0(2), REPEATED/GRP=TRT) model for balanced complete
    designs; df follows the two-stage convention (n - 1).
    """
    table = contrasts.table
    d = table["d"].to_numpy(dtype=float)
    n = len(d)
    if n < 3:
        raise ValueError(f"need at least 3 subjects (got {n})")
    est = float(np.mean(d))
    stderr = float(np.std(d, ddof=1) / math.sqrt(n))
    df = n - 1
    t95 = _t95(df)
    lo, hi = est - t95 * stderr, est + t95 * stderr
    passed = (lo >= math.log(FDA_LOWER)) and (hi <= math.log(FDA_UPPER))
    return UnscaledABEResult(
        metric=contrasts.metric,
        design=contrasts.design.kind,
        n_subjects=n,
        gmr=math.exp(est),
        log_diff=est,
        stderr=stderr,
        ci_lower=math.exp(lo),
        ci_upper=math.exp(hi),
        df=df,
        passed=bool(passed),
        point_within=bool(FDA_LOWER <= math.exp(est) <= FDA_UPPER),
    )


# ----------------------------------------------------------------------------
# RSABE machinery (Appendices F & G)
# ----------------------------------------------------------------------------

@dataclass
class RSABEResult:
    metric: str
    design: str
    n_subjects: int
    # I-analysis
    log_diff: float            # estimate of mu_T - mu_R (mean of I)
    stderr: float              # sqrt(MSE_I / n)
    df_I: int
    ci_lower: float            # 90% CI, ratio scale
    ci_upper: float
    gmr: float
    # s_wR analysis
    s_wR: float
    s_wR2: float
    df_d: int
    cv_wR_pct: float           # 100*sqrt(exp(s_wR2)-1)
    # NTI only
    s_wT: Optional[float] = None
    s_wT2: Optional[float] = None
    df_T: Optional[int] = None
    ratio_ci_lower: Optional[float] = None   # 90% CI for sigma_wT/sigma_wR
    ratio_ci_upper: Optional[float] = None
    ratio_upper_limit: Optional[float] = None  # CI upper limit vs delta=2.5
    # Howe bound
    theta: float = 0.0
    x: float = 0.0
    boundx: float = 0.0
    y: float = 0.0
    boundy: float = 0.0
    critbound: float = 0.0
    # decisions
    branch: str = ""           # "unscaled" | "rsabe" (HVD mixed scaling)
    unscaled_passed: bool = False
    rsabe_passed: bool = False
    variability_passed: Optional[bool] = None   # NTI sigma ratio criterion
    passed: bool = False       # overall (design-appropriate conjunction)

    def summary(self) -> str:
        lines = [
            f"{self.metric} [{self.design}, n={self.n_subjects}]",
            f"  GMR={self.gmr:.4f}, 90% CI=[{self.ci_lower:.4f}, {self.ci_upper:.4f}]",
            f"  s_wR={self.s_wR:.6f} (CV_wR={self.cv_wR_pct:.2f}%), df={self.df_d}",
        ]
        if self.branch:
            lines.append(f"  branch={self.branch}")
        if self.variability_passed is not None and self.ratio_ci_upper is not None:
            lines.append(
                f"  sigma_wT/sigma_wR={self.s_wT / self.s_wR:.4f}, "
                f"90% CI=[{self.ratio_ci_lower:.4f}, {self.ratio_ci_upper:.4f}], "
                f"limit<={NTI_VARIABILITY_LIMIT}: {'PASS' if self.variability_passed else 'FAIL'}"
            )
        if self.theta:
            lines.append(
                f"  theta={self.theta:.6f}, x={self.x:.6f}, boundx={self.boundx:.6f}, "
                f"y={self.y:.6f}, boundy={self.boundy:.6f}"
            )
            lines.append(f"  critbound={self.critbound:.6f} -> RSABE {'PASS' if self.rsabe_passed else 'FAIL'}")
        lines.append(f"  OVERALL: {'PASS' if self.passed else 'FAIL'}")
        return "\n".join(lines)


def _howe_critbound(x: float, boundx: float, s2wr: float, dfd: int, theta: float):
    """Return (y, boundy, critbound) per Appendices F & G."""
    y = -theta * s2wr
    boundy = y * dfd / float(stats.chi2.ppf(0.95, dfd))
    critbound = (x + y) + math.sqrt((boundx - x) ** 2 + (boundy - y) ** 2)
    return y, boundy, critbound


def _i_analysis(contrasts: SubjectContrasts, m: int):
    """I-analysis per the guidance recipes.

    Partial replicate: PROC GLM I~SEQ  -> estimate=grand mean, stderr=sqrt(MSE/n),
    df = n - m (m = 3 sequences).
    Full replicate:    PROC MIXED I~SEQ (DDFM=SATTERTH) -> same closed forms with
    df = n - 2.
    Returns (estimate, stderr, df, MSE_I).
    """
    table = contrasts.table
    I = table["I"].to_numpy(dtype=float)
    seqs = table["sequence"].to_numpy()
    n = len(I)
    ss, df = _within_sequence_ss(I, seqs)
    mse = ss / df
    estimate = float(np.mean(I))
    stderr = math.sqrt(mse / n)
    return estimate, stderr, df, mse


def _s_wR_analysis(contrasts: SubjectContrasts):
    """s_wR^2 from the D-analysis: within-sequence SS(D) / (2 (n - m))."""
    table = contrasts.table
    D = table["D"].to_numpy(dtype=float)
    seqs = table["sequence"].to_numpy()
    ss, df = _within_sequence_ss(D, seqs)
    s2wr = ss / (2.0 * df)
    return s2wr, df


def rsabe_critbound(
    estimate: float,
    stderr: float,
    df: int,
    s2wr: float,
    dfd: int,
    theta: float,
):
    """Low-level RSABE bound computation (exposed for testing/validation).

    Returns dict with x, boundx, y, boundy, critbound. ``estimate``/``stderr``
    come from the I-analysis; ``s2wr``/``dfd`` from the D-analysis.
    """
    t95 = _t95(df)
    lcl = estimate - t95 * stderr
    ucl = estimate + t95 * stderr
    boundx = max(abs(lcl), abs(ucl)) ** 2
    x = estimate ** 2 - stderr ** 2
    y, boundy, critbound = _howe_critbound(x, boundx, s2wr, dfd, theta)
    return {"x": x, "boundx": boundx, "y": y, "boundy": boundy,
            "critbound": critbound, "lcl": lcl, "ucl": ucl}


def rsabe_hvd(
    contrasts: SubjectContrasts,
) -> RSABEResult:
    """HVD analysis with mixed scaling (guidance Appendix G / Section III.C).

    Per endpoint: if s_wR < 0.294 -> unscaled TOST; else RSABE with
    theta = (ln 1.25 / 0.25)^2 and the point-estimate constraint
    GMR in [0.80, 1.25]. Requires a partial or full 4-period replicate design.
    """
    design = contrasts.design
    if design.kind not in (DESIGN_PARTIAL, DESIGN_FULL4):
        raise ValueError(
            f"RSABE-HVD requires TRR/RTR/RRT or TRTR/RTRT (got {design.kind})"
        )
    m = design.m
    table = contrasts.table
    n = len(table)

    est, stderr, df_I, _ = _i_analysis(contrasts, m)
    s2wr, df_d = _s_wR_analysis(contrasts)
    s_wr = math.sqrt(s2wr)
    cv_pct = 100.0 * math.sqrt(math.expm1(s2wr))

    t95 = _t95(df_I)
    ci_lo, ci_hi = est - t95 * stderr, est + t95 * stderr
    gmr = math.exp(est)
    unscaled = unscaled_abe(contrasts)

    res = RSABEResult(
        metric=contrasts.metric,
        design=design.kind,
        n_subjects=n,
        log_diff=est,
        stderr=stderr,
        df_I=df_I,
        ci_lower=math.exp(ci_lo),
        ci_upper=math.exp(ci_hi),
        gmr=gmr,
        s_wR=s_wr,
        s_wR2=s2wr,
        df_d=df_d,
        cv_wR_pct=cv_pct,
        theta=THETA_HVD,
        unscaled_passed=unscaled.passed,
    )

    if s_wr < HVD_SW_THRESHOLD:
        res.branch = "unscaled"
        res.rsabe_passed = False
        res.passed = unscaled.passed
    else:
        res.branch = "rsabe"
        b = rsabe_critbound(est, stderr, df_I, s2wr, df_d, THETA_HVD)
        res.x, res.boundx, res.y, res.boundy = b["x"], b["boundx"], b["y"], b["boundy"]
        res.critbound = b["critbound"]
        res.rsabe_passed = bool(res.critbound <= 0.0)
        point_ok = FDA_LOWER <= gmr <= FDA_UPPER
        res.passed = bool(res.rsabe_passed and point_ok)
    return res


def rsabe_nti(
    contrasts: SubjectContrasts,
) -> RSABEResult:
    """NTI analysis (guidance Appendix F / Section III.B).

    BE requires ALL of:
      1. RSABE: critbound <= 0 with theta = (ln(1/0.9)/0.1)^2,
      2. unscaled ABE: 90% CI within [0.80, 1.25],
      3. variability: upper limit of the 90% CI for sigma_wT/sigma_wR <= 2.5
         (F-based CI, alpha = 0.1, one-sided convention per the guidance).
    Requires the full 4-period replicate design (TRTR/RTRT); sigma_wT is not
    estimable from partial replicates.
    """
    design = contrasts.design
    if design.kind != DESIGN_FULL4:
        raise ValueError(
            "RSABE-NTI requires the full 4-period replicate design TRTR/RTRT "
            f"(got {design.kind})"
        )
    m = design.m
    table = contrasts.table
    n = len(table)

    est, stderr, df_I, _ = _i_analysis(contrasts, m)
    s2wr, df_d = _s_wR_analysis(contrasts)

    # sigma_wT^2 from within-subject test differences Tdiff (T1 - T2),
    # symmetric to the D-analysis: within-sequence SS(Tdiff) / (2 (n - m))
    Tdiff = table["Tdiff"].to_numpy(dtype=float)
    seqs = table["sequence"].to_numpy()
    ss_t, df_t = _within_sequence_ss(Tdiff, seqs)
    s2wt = ss_t / (2.0 * df_t)

    s_wr = math.sqrt(s2wr)
    s_wt = math.sqrt(s2wt)
    cv_pct = 100.0 * math.sqrt(math.expm1(s2wr))

    # 90% CI for sigma_wT / sigma_wR (guidance Section III.B), alpha = 0.1:
    #   [ (sWT/sWR) * sqrt(F_{alpha/2}(v1,v2)), (sWT/sWR) * sqrt(F_{1-alpha/2}(v1,v2)) ]
    # where F_p denotes the quantile with probability p to its right (equivalently
    # scipy.stats.f.ppf(1 - p, v1, v2)); the guidance CI is
    #   lower = (sWT/sWR) * sqrt(f.ppf(alpha/2, v1, v2))
    #   upper = (sWT/sWR) * sqrt(f.ppf(1 - alpha/2, v1, v2))
    alpha = 0.10
    v1, v2 = df_t, df_d
    ratio = s_wt / s_wr
    f_lo = float(stats.f.ppf(alpha / 2.0, v1, v2))
    f_hi = float(stats.f.ppf(1.0 - alpha / 2.0, v1, v2))
    ratio_lo = ratio * math.sqrt(f_lo)
    ratio_hi = ratio * math.sqrt(f_hi)

    unscaled = unscaled_abe(contrasts)
    b = rsabe_critbound(est, stderr, df_I, s2wr, df_d, THETA_NTIS)

    res = RSABEResult(
        metric=contrasts.metric,
        design=design.kind,
        n_subjects=n,
        log_diff=est,
        stderr=stderr,
        df_I=df_I,
        ci_lower=math.exp(est - _t95(df_I) * stderr),
        ci_upper=math.exp(est + _t95(df_I) * stderr),
        gmr=math.exp(est),
        s_wR=s_wr,
        s_wR2=s2wr,
        df_d=df_d,
        cv_wR_pct=cv_pct,
        s_wT=s_wt,
        s_wT2=s2wt,
        df_T=df_t,
        ratio_ci_lower=ratio_lo,
        ratio_ci_upper=ratio_hi,
        ratio_upper_limit=NTI_VARIABILITY_LIMIT,
        theta=THETA_NTIS,
        x=b["x"],
        boundx=b["boundx"],
        y=b["y"],
        boundy=b["boundy"],
        critbound=b["critbound"],
        branch="rsabe",
        unscaled_passed=unscaled.passed,
        variability_passed=bool(ratio_hi <= NTI_VARIABILITY_LIMIT),
    )
    res.rsabe_passed = bool(res.critbound <= 0.0)
    res.passed = bool(res.rsabe_passed and res.unscaled_passed and res.variability_passed)
    return res


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------

@dataclass
class BEAnalysisOutput:
    metric: str
    design: str
    unscaled: Optional[UnscaledABEResult]
    hvd: Optional[RSABEResult]
    nti: Optional[RSABEResult]

    @property
    def passed(self) -> bool:
        if self.hvd is not None:
            return self.hvd.passed
        if self.nti is not None:
            return self.nti.passed
        return bool(self.unscaled and self.unscaled.passed)

    def summary(self) -> str:
        parts = []
        if self.unscaled:
            parts.append(self.unscaled.summary())
        if self.hvd:
            parts.append(self.hvd.summary())
        if self.nti:
            parts.append(self.nti.summary())
        return "\n\n".join(parts)


def replicate_be_analysis(
    df: pd.DataFrame,
    metric: str,
    nti: bool = False,
    design: Optional[DesignInfo] = None,
    subject: str = "subject",
    sequence: str = "sequence",
    period: str = "period",
    treatment: str = "treatment",
    test_label: str = "Test",
    reference_label: str = "Reference",
) -> BEAnalysisOutput:
    """Run the design-appropriate BE analysis for one PK metric.

    Parameters
    ----------
    df : study-period level data with the ``metric`` column on its original scale.
    metric : PK parameter column name (e.g. "AUCinf", "Cmax").
    nti : True -> NTI pathway (requires full 4-period replicate design).

    Dispatch
    --------
    * partial replicate / full 4-period, nti=False -> RSABE-HVD (mixed scaling)
    * partial replicate / full 4-period, nti=True  -> RSABE-NTI (full 4-period only)
    * full 3-period (TRT/RTR) or 2x2               -> unscaled ABE (two-stage)
    """
    contrasts = per_subject_contrasts(
        df, metric, design=design, subject=subject, sequence=sequence,
        period=period, treatment=treatment, test_label=test_label,
        reference_label=reference_label,
    )
    kind = contrasts.design.kind
    out = BEAnalysisOutput(metric=metric, design=kind, unscaled=None, hvd=None, nti=None)

    if kind in (DESIGN_2X2, DESIGN_FULL3):
        out.unscaled = unscaled_abe(contrasts)
    elif nti:
        out.nti = rsabe_nti(contrasts)
    else:
        out.hvd = rsabe_hvd(contrasts)
        out.unscaled = unscaled_abe(contrasts)
    return out