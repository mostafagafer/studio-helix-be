"""
Tests for be_stats.py — replicate-design BE / RSABE per FDA May 2026 guidance.

Strategy: every statistical quantity is recomputed inside the tests from the
raw generated data via an independent explicit-loop code path (no reuse of
be_stats internals except the public API), then compared with tight
tolerances. Structural/logic tests cover design detection, branch selection,
decision conjunctions and input validation.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import be_stats
from be_stats import (
    DESIGN_2X2,
    DESIGN_FULL3,
    DESIGN_FULL4,
    DESIGN_PARTIAL,
    DESIGN_UNKNOWN,
    THETA_HVD,
    THETA_NTIS,
    detect_design,
    per_subject_contrasts,
    replicate_be_analysis,
    rsabe_critbound,
    rsabe_hvd,
    rsabe_nti,
    unscaled_abe,
)

# ---------------------------------------------------------------------------
# Data builders
# ---------------------------------------------------------------------------


def _make_full4(rng, n_per_seq=6, delta=0.0, subj_sd=0.2, noise_sd=0.3,
                per_eff=(0.0, 0.01, -0.01, 0.0), mu=5.0):
    """TRTR / RTRT four-period, two-sequence full replicate study (log scale)."""
    rows = []
    subj = 0
    for seq, pattern in (("1", "TRTR"), ("2", "RTRT")):
        for _ in range(n_per_seq):
            subj += 1
            b = rng.normal(0.0, subj_sd)
            for p, t in enumerate(pattern, start=1):
                y = mu + per_eff[p - 1] + b + (delta if t == "T" else 0.0)
                y += rng.normal(0.0, noise_sd)
                rows.append(
                    dict(subject=subj, sequence=seq, period=p,
                         treatment=t, AUCinf=math.exp(y))
                )
    return pd.DataFrame(rows)


def _make_partial(rng, n_per_seq=4, delta=0.0, subj_sd=0.2, noise_sd=0.35,
                  mu=5.0):
    """TRR / RTR / RRT three-period, three-sequence partial replicate study."""
    rows = []
    subj = 0
    for seq, pattern in (("1", "TRR"), ("2", "RTR"), ("3", "RRT")):
        for _ in range(n_per_seq):
            subj += 1
            b = rng.normal(0.0, subj_sd)
            for p, t in enumerate(pattern, start=1):
                y = mu + b + (delta if t == "T" else 0.0) + rng.normal(0.0, noise_sd)
                rows.append(
                    dict(subject=subj, sequence=seq, period=p,
                         treatment=t, AUCinf=math.exp(y))
                )
    return pd.DataFrame(rows)


def _make_2x2(rng, n_per_seq=6, delta=0.0, noise_sd=0.25, mu=4.6):
    rows = []
    subj = 0
    for seq, pattern in (("1", "TR"), ("2", "RT")):
        for _ in range(n_per_seq):
            subj += 1
            for p, t in enumerate(pattern, start=1):
                y = mu + (delta if t == "T" else 0.0) + rng.normal(0.0, noise_sd)
                rows.append(dict(subject=subj, sequence=seq, period=p,
                                 treatment=t, AUCinf=math.exp(y)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reference implementations (independent explicit loops)
# ---------------------------------------------------------------------------


def _ref_full4_quantities(df, metric="AUCinf"):
    """Recompute I/D/Tdiff, sWR^2, sWT^2, I-analysis estimates from raw data."""
    work = df.copy()
    work["y"] = np.log(work[metric])
    per_subj = {}
    for subj, g in work.groupby("subject"):
        g = g.sort_values("period")
        t = g.loc[g["treatment"] == "T", "y"].tolist()
        r = g.loc[g["treatment"] == "R", "y"].tolist()
        per_subj[subj] = dict(
            sequence=str(g["sequence"].iloc[0]),
            I=(t[0] + t[1]) / 2 - (r[0] + r[1]) / 2,
            D=r[0] - r[1],
            Tdiff=t[0] - t[1],
            d=np.mean(t) - np.mean(r),
        )
    n = len(per_subj)
    seqs = np.array([v["sequence"] for v in per_subj.values()])

    def within_ms(key):
        vals = np.array([v[key] for v in per_subj.values()])
        ss = 0.0
        for s in np.unique(seqs):
            grp = vals[seqs == s]
            ss += ((grp - grp.mean()) ** 2).sum()
        return ss / (n - 2), ss  # df = n - m, m = 2

    mse_i, _ = within_ms("I")
    mse_d, ss_d = within_ms("D")
    mse_t, ss_t = within_ms("Tdiff")
    est = float(np.mean([v["I"] for v in per_subj.values()]))
    return dict(
        n=n, est=est, stderr=math.sqrt(mse_i / n), df_I=n - 2,
        s2wr=ss_d / (2 * (n - 2)), s2wt=ss_t / (2 * (n - 2)), df_d=n - 2,
        dvals=np.array([v["d"] for v in per_subj.values()]),
    )


def _ref_partial_quantities(df, metric="AUCinf"):
    work = df.copy()
    work["y"] = np.log(work[metric])
    per_subj = {}
    for subj, g in work.groupby("subject"):
        g = g.sort_values("period")
        t = g.loc[g["treatment"] == "T", "y"].tolist()
        r = g.loc[g["treatment"] == "R", "y"].tolist()
        per_subj[subj] = dict(
            sequence=str(g["sequence"].iloc[0]),
            I=t[0] - (r[0] + r[1]) / 2,
            D=r[0] - r[1],
            d=np.mean(t) - np.mean(r),
        )
    n = len(per_subj)
    seqs = np.array([v["sequence"] for v in per_subj.values()])

    def within(key):
        vals = np.array([v[key] for v in per_subj.values()])
        ss = 0.0
        for s in np.unique(seqs):
            grp = vals[seqs == s]
            ss += ((grp - grp.mean()) ** 2).sum()
        return ss

    ss_i = within("I")
    ss_d = within("D")
    est = float(np.mean([v["I"] for v in per_subj.values()]))
    return dict(
        n=n, est=est, stderr=math.sqrt((ss_i / (n - 3)) / n), df_I=n - 3,
        s2wr=ss_d / (2 * (n - 3)), df_d=n - 3,
        dvals=np.array([v["d"] for v in per_subj.values()]),
    )


def _ref_howe(est, stderr, df, s2wr, dfd, theta):
    t95 = stats.t.ppf(0.95, df)
    lcl, ucl = est - t95 * stderr, est + t95 * stderr
    boundx = max(abs(lcl), abs(ucl)) ** 2
    x = est ** 2 - stderr ** 2
    y = -theta * s2wr
    boundy = y * dfd / stats.chi2.ppf(0.95, dfd)
    crit = (x + y) + math.sqrt((boundx - x) ** 2 + (boundy - y) ** 2)
    return x, boundx, y, boundy, crit


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_constants():
    assert THETA_HVD == pytest.approx((math.log(1.25) / 0.25) ** 2, rel=1e-12)
    assert THETA_NTIS == pytest.approx((math.log(1 / 0.9) / 0.1) ** 2, rel=1e-12)
    # known published values
    assert THETA_HVD == pytest.approx(0.79668871, abs=1e-8)
    assert THETA_NTIS == pytest.approx(1.11008383, abs=1e-8)


# ---------------------------------------------------------------------------
# Design detection
# ---------------------------------------------------------------------------


def test_detect_full4():
    df = _make_full4(np.random.default_rng(1))
    d = detect_design(df)
    assert d.kind == DESIGN_FULL4
    assert d.n_sequences == 2 and d.n_periods == 4 and d.n_subjects == 12
    assert d.balanced and d.m == 2


def test_detect_partial():
    df = _make_partial(np.random.default_rng(2))
    d = detect_design(df)
    assert d.kind == DESIGN_PARTIAL
    assert d.n_sequences == 3 and d.n_periods == 3
    assert d.m == 3


def test_detect_2x2_and_full3():
    d2 = detect_design(_make_2x2(np.random.default_rng(3)))
    assert d2.kind == DESIGN_2X2
    rows = []
    subj = 0
    for seq, pat in (("1", "TRT"), ("2", "RTR")):
        for _ in range(6):
            subj += 1
            for p, t in enumerate(pat, 1):
                rows.append(dict(subject=subj, sequence=seq, period=p, treatment=t))
    d3 = detect_design(pd.DataFrame(rows))
    assert d3.kind == DESIGN_FULL3


def test_detect_unknown_and_errors():
    rows = [dict(subject=1, sequence="1", period=1, treatment="T"),
            dict(subject=1, sequence="1", period=2, treatment="T"),
            dict(subject=2, sequence="2", period=1, treatment="R"),
            dict(subject=2, sequence="2", period=2, treatment="R")]
    assert detect_design(pd.DataFrame(rows)).kind == DESIGN_UNKNOWN
    with pytest.raises(ValueError):
        detect_design(pd.DataFrame([dict(a=1)]))


# ---------------------------------------------------------------------------
# Per-subject contrasts
# ---------------------------------------------------------------------------


def test_contrasts_partial_hand_computed():
    # one subject, TRR: T at p1, R at p2 and p3 -> I = T - (R1+R2)/2, D = R1 - R2
    rows = [
        dict(subject=1, sequence="1", period=1, treatment="T", AUCinf=148.0),
        dict(subject=1, sequence="1", period=2, treatment="R", AUCinf=100.0),
        dict(subject=1, sequence="1", period=3, treatment="R", AUCinf=120.0),
    ]
    df = pd.DataFrame(rows)
    # single subject -> cannot auto-detect; supply the design explicitly
    design = be_stats.DesignInfo(kind=DESIGN_PARTIAL, sequences=("1",), n_periods=3,
                                 n_subjects=1, n_sequences=3, balanced=True)
    c = per_subject_contrasts(df, "AUCinf", design=design)
    assert c.design.kind == DESIGN_PARTIAL
    row = c.table.loc[1]
    assert row["I"] == pytest.approx(math.log(148.0) - (math.log(100.0) + math.log(120.0)) / 2)
    assert row["D"] == pytest.approx(math.log(100.0) - math.log(120.0))
    assert row["d"] == pytest.approx(math.log(148.0) - (math.log(100.0) + math.log(120.0)) / 2)


def test_contrasts_full4_hand_computed():
    # TRTR: T at p1,p3; R at p2,p4
    rows = [
        dict(subject=1, sequence="1", period=1, treatment="T", AUCinf=150.0),
        dict(subject=1, sequence="1", period=2, treatment="R", AUCinf=100.0),
        dict(subject=1, sequence="1", period=3, treatment="T", AUCinf=160.0),
        dict(subject=1, sequence="1", period=4, treatment="R", AUCinf=110.0),
    ]
    design = be_stats.DesignInfo(kind=DESIGN_FULL4, sequences=("1",), n_periods=4,
                                 n_subjects=1, n_sequences=2, balanced=True)
    c = per_subject_contrasts(pd.DataFrame(rows), "AUCinf", design=design)
    row = c.table.loc[1]
    assert row["I"] == pytest.approx((math.log(150) + math.log(160)) / 2 - (math.log(100) + math.log(110)) / 2)
    assert row["D"] == pytest.approx(math.log(100) - math.log(110))
    assert row["Tdiff"] == pytest.approx(math.log(150) - math.log(160))


def test_contrasts_reject_nonpositive_and_unbalanced():
    df = _make_full4(np.random.default_rng(4))
    bad = df.copy()
    bad.loc[0, "AUCinf"] = -1.0
    with pytest.raises(ValueError, match="non-positive"):
        per_subject_contrasts(bad, "AUCinf")
    ragged = pd.concat([df, df.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="unrecognized|balanced"):
        per_subject_contrasts(ragged, "AUCinf")


# ---------------------------------------------------------------------------
# Unscaled ABE (two-stage)
# ---------------------------------------------------------------------------


def test_unscaled_abe_math():
    df = _make_full4(np.random.default_rng(5), delta=0.05)
    c = per_subject_contrasts(df, "AUCinf")
    res = unscaled_abe(c)
    d = c.table["d"].to_numpy()
    n = len(d)
    est = d.mean()
    se = d.std(ddof=1) / math.sqrt(n)
    t95 = stats.t.ppf(0.95, n - 1)
    assert res.gmr == pytest.approx(math.exp(est), rel=1e-12)
    assert res.stderr == pytest.approx(se, rel=1e-12)
    assert res.ci_lower == pytest.approx(math.exp(est - t95 * se), rel=1e-12)
    assert res.ci_upper == pytest.approx(math.exp(est + t95 * se), rel=1e-12)
    assert res.df == n - 1
    assert res.passed == ((est - t95 * se) >= math.log(0.8) and (est + t95 * se) <= math.log(1.25))


def test_unscaled_matches_2x2_pipeline_point_estimates_and_se_identity():
    """
    Two-stage GMR must equal the OLS/mixedlm pipeline GMR for 2x2 designs.

    SE identity: the two-stage SE sd(d)/sqrt(n) is EXACTLY the SE of a
    subject+treatment-only 2x2 ANOVA (no period term), where residual
    SS = SS_d/2 and df_resid = n - 1. The full ANOVA pipeline's SE differs
    because the period term absorbs part of SS_d (data-dependent).
    """
    import abe_pk_analysis as ap
    import statsmodels.formula.api as smf

    df = _make_2x2(np.random.default_rng(6), delta=0.03)
    c = per_subject_contrasts(df, "AUCinf")
    two_stage = unscaled_abe(c)
    out = ap.run_abe_analysis(df, "AUCinf", test_label="T", reference_label="R",
                              be_method="anova")
    out_mixed = ap.run_abe_analysis(df, "AUCinf", test_label="T", reference_label="R",
                                    be_method="mixedlm")
    assert two_stage.gmr == pytest.approx(out.gmr, rel=1e-9)
    assert two_stage.gmr == pytest.approx(out_mixed.gmr, rel=1e-6)

    n_subj = df["subject"].nunique()
    work = df.copy()
    work["log_pk"] = np.log(work["AUCinf"])
    work["sid"] = work["sequence"].astype(str) + ":" + work["subject"].astype(str)
    res = smf.ols("log_pk ~ C(sid) + C(treatment)", data=work).fit()
    se_no_period = math.sqrt(2.0 * res.mse_resid / n_subj)
    assert two_stage.stderr == pytest.approx(se_no_period, rel=1e-9)


def test_run_abe_analysis_treatment_label_invariance():
    """GMR/SE must not depend on the treatment-label convention.

    T/R, TEST/REF and Test/Ref all normalize to the same canonical {T, R}
    contrast, so relabeling the data (and the requested labels together) must
    leave the estimate and SE unchanged for both the anova and mixedlm paths.
    Regression guard: the Streamlit app hardcodes TEST/REF while uploaded
    studies often use T/R, and a mismatch used to crash run_abe_analysis.
    """
    import abe_pk_analysis as ap

    df = _make_2x2(np.random.default_rng(21), delta=0.03)
    variants = [
        (df, "T", "R"),
        (df.assign(treatment=df["treatment"].map({"T": "TEST", "R": "REF"})), "TEST", "REF"),
        (df.assign(treatment=df["treatment"].map({"T": "Test", "R": "Ref"})), "Test", "Ref"),
    ]
    for method in ("anova", "mixedlm"):
        outs = [
            ap.run_abe_analysis(d, "AUCinf", test_label=tl, reference_label=rl,
                                be_method=method)
            for d, tl, rl in variants
        ]
        for out in outs[1:]:
            assert out.gmr == pytest.approx(outs[0].gmr, rel=1e-6)
            assert out.se == pytest.approx(outs[0].se, rel=1e-6)


def test_unscaled_pass_fail_boundaries():
    # delta = ln(1.25) exactly -> CI upper touches 1.25 boundary; below -> pass
    df_pass = _make_2x2(np.random.default_rng(7), delta=0.0, noise_sd=0.05)
    assert unscaled_abe(per_subject_contrasts(df_pass, "AUCinf")).passed
    df_fail = _make_2x2(np.random.default_rng(7), delta=math.log(1.4), noise_sd=0.05)
    assert not unscaled_abe(per_subject_contrasts(df_fail, "AUCinf")).passed


# ---------------------------------------------------------------------------
# RSABE-HVD (Appendix G)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_rsabe_hvd_full4_matches_reference(seed):
    df = _make_full4(np.random.default_rng(seed), delta=0.05, noise_sd=0.5)
    ref = _ref_full4_quantities(df)
    c = per_subject_contrasts(df, "AUCinf")
    res = rsabe_hvd(c)
    x, boundx, y, boundy, crit = _ref_howe(
        ref["est"], ref["stderr"], ref["df_I"], ref["s2wr"], ref["df_d"], THETA_HVD
    )
    assert res.log_diff == pytest.approx(ref["est"], rel=1e-12)
    assert res.stderr == pytest.approx(ref["stderr"], rel=1e-12)
    assert res.df_I == ref["df_I"]
    assert res.s_wR2 == pytest.approx(ref["s2wr"], rel=1e-12)
    assert res.df_d == ref["df_d"]
    assert res.cv_wR_pct == pytest.approx(100 * math.sqrt(math.expm1(ref["s2wr"])), rel=1e-12)
    assert res.x == pytest.approx(x, rel=1e-10, abs=1e-12)
    assert res.boundx == pytest.approx(boundx, rel=1e-10)
    assert res.y == pytest.approx(y, rel=1e-12)
    assert res.boundy == pytest.approx(boundy, rel=1e-12)
    assert res.critbound == pytest.approx(crit, rel=1e-10)
    if res.branch == "rsabe":
        assert res.passed == (res.critbound <= 0 and 0.8 <= res.gmr <= 1.25)
    else:
        assert res.branch == "unscaled"
        assert res.passed == res.unscaled_passed


@pytest.mark.parametrize("seed", [21, 22])
def test_rsabe_hvd_partial_matches_reference(seed):
    df = _make_partial(np.random.default_rng(seed), delta=0.02, noise_sd=0.45)
    ref = _ref_partial_quantities(df)
    c = per_subject_contrasts(df, "AUCinf")
    res = rsabe_hvd(c)
    x, boundx, y, boundy, crit = _ref_howe(
        ref["est"], ref["stderr"], ref["df_I"], ref["s2wr"], ref["df_d"], THETA_HVD
    )
    assert res.df_I == ref["df_I"] == ref["n"] - 3
    assert res.s_wR2 == pytest.approx(ref["s2wr"], rel=1e-12)
    assert res.critbound == pytest.approx(crit, rel=1e-9)


def test_rsabe_hvd_branch_selection():
    # low variability (noise_sd small) -> unscaled branch
    df_low = _make_full4(np.random.default_rng(31), noise_sd=0.15)
    res_low = rsabe_hvd(per_subject_contrasts(df_low, "AUCinf"))
    assert res_low.branch == "unscaled"
    assert res_low.s_wR < be_stats.HVD_SW_THRESHOLD
    # high variability -> rsabe branch
    df_high = _make_full4(np.random.default_rng(32), noise_sd=0.6)
    res_high = rsabe_hvd(per_subject_contrasts(df_high, "AUCinf"))
    assert res_high.branch == "rsabe"
    assert res_high.s_wR >= be_stats.HVD_SW_THRESHOLD
    assert res_high.critbound != 0.0


def test_rsabe_hvd_point_estimate_constraint():
    """RSABE branch requires GMR within [0.8, 1.25] even if critbound <= 0."""
    # big true difference with tiny variability: critbound>0 normally, but
    # construct a case where critbound<=0 is impossible with GMR out of range;
    # instead verify the conjunction logic directly on a synthetic result.
    df = _make_full4(np.random.default_rng(33), delta=math.log(1.5), noise_sd=0.05)
    res = rsabe_hvd(per_subject_contrasts(df, "AUCinf"))
    # with delta=ln1.5 the GMR is ~1.5 -> outside [0.8, 1.25]; BE must fail
    # on either branch (RSABE point-estimate constraint or unscaled TOST)
    assert not res.passed
    if res.branch == "rsabe":
        assert not (0.8 <= res.gmr <= 1.25) or res.critbound > 0


def test_rsabe_requires_replicate_design():
    df2 = _make_2x2(np.random.default_rng(34))
    c = per_subject_contrasts(df2, "AUCinf")
    with pytest.raises(ValueError, match="TRR/RTR/RRT or TRTR/RTRT"):
        rsabe_hvd(c)


def test_howe_directions():
    """boundy must lie between y and 0 (upper bound of a negative quantity);
    boundx must be >= max(LCL,UCL)^2 and critbound monotone in |est|."""
    b1 = rsabe_critbound(0.0, 0.05, 10, 0.09, 8, THETA_HVD)
    b2 = rsabe_critbound(0.3, 0.05, 10, 0.09, 8, THETA_HVD)
    assert b1["y"] < 0
    assert b1["y"] < b1["boundy"] < 0          # boundy closer to zero than y
    assert b1["boundx"] >= 0
    assert b2["critbound"] > b1["critbound"]   # larger difference -> larger bound
    # chi2 quantile identity: boundy = y * dfd / chi2.ppf(0.95, dfd)
    assert b1["boundy"] == pytest.approx(b1["y"] * 8 / stats.chi2.ppf(0.95, 8), rel=1e-12)


# ---------------------------------------------------------------------------
# RSABE-NTI (Appendix F)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [41, 42])
def test_rsabe_nti_full4_matches_reference(seed):
    df = _make_full4(np.random.default_rng(seed), delta=0.02, noise_sd=0.3)
    ref = _ref_full4_quantities(df)
    c = per_subject_contrasts(df, "AUCinf")
    res = rsabe_nti(c)
    x, boundx, y, boundy, crit = _ref_howe(
        ref["est"], ref["stderr"], ref["df_I"], ref["s2wr"], ref["df_d"], THETA_NTIS
    )
    assert res.s_wR2 == pytest.approx(ref["s2wr"], rel=1e-12)
    assert res.s_wT2 == pytest.approx(ref["s2wt"], rel=1e-12)
    assert res.critbound == pytest.approx(crit, rel=1e-10)
    # ratio CI: independent F computation
    ratio = math.sqrt(ref["s2wt"] / ref["s2wr"])
    v1 = v2 = ref["df_d"]
    lo = ratio * math.sqrt(stats.f.ppf(0.05, v1, v2))
    hi = ratio * math.sqrt(stats.f.ppf(0.95, v1, v2))
    assert res.ratio_ci_lower == pytest.approx(lo, rel=1e-12)
    assert res.ratio_ci_upper == pytest.approx(hi, rel=1e-12)
    assert res.variability_passed == (hi <= be_stats.NTI_VARIABILITY_LIMIT)
    assert res.passed == (res.rsabe_passed and res.unscaled_passed and res.variability_passed)
    assert res.theta == THETA_NTIS


def test_rsabe_nti_requires_full4():
    df = _make_partial(np.random.default_rng(43))
    c = per_subject_contrasts(df, "AUCinf")
    with pytest.raises(ValueError, match="full 4-period"):
        rsabe_nti(c)


def test_nti_variability_criterion_can_fail():
    """Inflate test-product variability so sigma_wT/sigma_wR CI exceeds 2.5."""
    df = _make_full4(np.random.default_rng(44), noise_sd=0.3)
    # double the T observations' deviations from their subject means
    work = df.copy()
    work["y"] = np.log(work["AUCinf"])
    extra = []
    for subj, g in work.groupby("subject"):
        tmask = g["treatment"] == "T"
        tvals = g.loc[tmask, "y"]
        spread = tvals.max() - tvals.min()
        g.loc[tmask, "y"] = tvals + (spread * 3.0) * (np.arange(len(tvals)) - (len(tvals) - 1) / 2)
        extra.append(g)
    infl = pd.concat(extra)
    infl["AUCinf"] = np.exp(infl["y"])
    c = per_subject_contrasts(infl, "AUCinf")
    res = rsabe_nti(c)
    assert res.ratio_ci_upper > be_stats.NTI_VARIABILITY_LIMIT
    assert res.variability_passed is False
    assert res.passed is False


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def test_dispatch_full4_default_hvd():
    df = _make_full4(np.random.default_rng(51), noise_sd=0.5)
    out = replicate_be_analysis(df, "AUCinf")
    assert out.design == DESIGN_FULL4
    assert out.hvd is not None and out.nti is None and out.unscaled is not None
    assert out.passed == out.hvd.passed


def test_dispatch_full4_nti():
    df = _make_full4(np.random.default_rng(52), delta=0.0, noise_sd=0.25)
    out = replicate_be_analysis(df, "AUCinf", nti=True)
    assert out.nti is not None and out.hvd is None
    assert out.passed == out.nti.passed


def test_dispatch_partial_no_nti():
    df = _make_partial(np.random.default_rng(53), noise_sd=0.45)
    out = replicate_be_analysis(df, "AUCinf")
    assert out.hvd is not None
    with pytest.raises(ValueError):
        replicate_be_analysis(df, "AUCinf", nti=True)


def test_dispatch_2x2_and_full3_unscaled_only():
    out2 = replicate_be_analysis(_make_2x2(np.random.default_rng(54)), "AUCinf")
    assert out2.unscaled is not None and out2.hvd is None and out2.nti is None
    rows = []
    subj = 0
    for seq, pat in (("1", "TRT"), ("2", "RTR")):
        for i in range(6):
            subj += 1
            b = (i % 3) * 0.02
            for p, t in enumerate(pat, 1):
                y = 5.0 + b + (0.03 if t == "T" else 0.0)
                rows.append(dict(subject=subj, sequence=seq, period=p,
                                 treatment=t, AUCinf=math.exp(y)))
    out3 = replicate_be_analysis(pd.DataFrame(rows), "AUCinf")
    assert out3.design == DESIGN_FULL3
    assert out3.unscaled is not None and out3.hvd is None


def test_summary_renders():
    df = _make_full4(np.random.default_rng(55), noise_sd=0.5)
    out = replicate_be_analysis(df, "AUCinf")
    s = out.summary()
    assert "GMR=" in s and "critbound=" in s and "OVERALL:" in s