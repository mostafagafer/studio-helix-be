"""
Average Bioequivalence (ABE) and noncompartmental PK analysis in Python.

This script has two workflows:

1. Calculate PK parameters from concentration-time data, similar to common
   WinNonlin noncompartmental analysis outputs.
2. Run an FDA-style 2-sequence, 2-period, 2-treatment crossover ABE analysis
   on a selected PK metric using pandas, statsmodels, and scipy.

Required packages:
    pip install pandas numpy scipy statsmodels openpyxl

Concentration-time input columns:
    subject, sequence, period, treatment, time, concentration

ABE input columns, if PK metrics are already calculated:
    subject, sequence, period, treatment, PK_metric

SAS PROC MIXED equivalent for ABE:
    PROC MIXED DATA=pk;
      CLASS sequence subject period treatment;
      MODEL log_pk = sequence period treatment / DDFM=RESIDUAL;
      RANDOM subject(sequence);
      LSMEANS treatment / PDIFF CL ALPHA=0.10;
    RUN;
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats

from be_stats import _normalize_treatment


FDA_LOWER = 0.80
FDA_UPPER = 1.25

COLUMN_ALIASES = {
    "Subject": "subject",
    "SUBJECT": "subject",
    "Subj": "subject",
    "Period": "period",
    "PERIOD": "period",
    "Formulation": "treatment",
    "FORMULATION": "treatment",
    "Treatment": "treatment",
    "TREATMENT": "treatment",
    "Sequence": "sequence",
    "SEQUENCE": "sequence",
    "Time": "time",
    "TIME": "time",
    "Conc": "concentration",
    "CONC": "concentration",
    "Concentration": "concentration",
    "CONCENTRATION": "concentration",
}


@dataclass
class ABEOutput:
    metric: str
    log_difference: float
    log_ci_lower: float
    log_ci_upper: float
    gmr: float
    ci_lower: float
    ci_upper: float
    se: float
    df_resid: float
    passed: bool
    method: str = "mixedlm"


def load_table(path: str | Path, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load CSV or Excel data."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}. Put the file in this folder or pass its full path."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=sheet_name if sheet_name is not None else 0)
        return normalize_columns(df)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        return normalize_columns(df)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common Phoenix WinNonlin/export column names to script names."""
    normalized = df.copy()
    normalized.columns = [
        COLUMN_ALIASES.get(str(col).strip(), str(col).strip()) for col in normalized.columns
    ]
    return normalized


def validate_columns(df: pd.DataFrame, required: list[str], dataset_name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")


def terminal_lambda_z(
    time: np.ndarray,
    concentration: np.ndarray,
    terminal_points: int = 3,
    auto_select: bool = True,
) -> tuple[float, float, float, int]:
    """
    Estimate terminal elimination rate constant lambda_z.

    This fits:
        ln(concentration) = intercept - lambda_z * time

    With auto_select=True, candidate terminal phases are the last 3, 4, ...
    positive post-Cmax points. The selected phase has the highest adjusted R2,
    similar to common WinNonlin/Phoenix automatic lambda_z selection behavior.
    For production work, review the selected terminal phase for each profile.
    """
    positive = concentration > 0
    t = time[positive]
    c = concentration[positive]

    if len(t) < terminal_points:
        return np.nan, np.nan, np.nan, 0

    cmax_pos = int(np.nanargmax(c))
    t = t[cmax_pos:]
    c = c[cmax_pos:]
    if len(t) < terminal_points:
        return np.nan, np.nan, np.nan, 0

    candidate_sizes = range(terminal_points, len(t) + 1) if auto_select else [terminal_points]
    best: tuple[float, float, float, int] | None = None
    best_adj_r2 = -np.inf

    for n_points in candidate_sizes:
        t_terminal = t[-n_points:]
        log_c_terminal = np.log(c[-n_points:])
        slope, _intercept, r_value, _p_value, _std_err = stats.linregress(
            t_terminal, log_c_terminal
        )
        lambda_z = -slope
        r2 = r_value**2
        if lambda_z <= 0:
            continue

        # Adjusted R2 for simple linear regression with one predictor.
        if n_points > 2:
            adj_r2 = 1.0 - (1.0 - r2) * (n_points - 1.0) / (n_points - 2.0)
        else:
            adj_r2 = r2

        if adj_r2 > best_adj_r2:
            half_life = np.log(2.0) / lambda_z
            best = (lambda_z, half_life, r2, n_points)
            best_adj_r2 = adj_r2

    if best is None:
        return np.nan, np.nan, np.nan, 0

    return best


def auc_linear_up_log_down(time: np.ndarray, concentration: np.ndarray) -> float:
    """
    Calculate AUClast using linear-up/log-down trapezoids.

    Rising or equal concentrations use the linear trapezoid. Declining positive
    concentrations use the logarithmic trapezoid. Intervals involving zero use
    the linear trapezoid.
    """
    auc = 0.0
    for i in range(1, len(time)):
        t0, t1 = time[i - 1], time[i]
        c0, c1 = concentration[i - 1], concentration[i]
        dt = t1 - t0
        if dt < 0:
            raise ValueError("Time values must be sorted ascending within each profile")
        if c0 > 0 and c1 > 0 and c1 < c0:
            auc += dt * (c0 - c1) / np.log(c0 / c1)
        else:
            auc += dt * (c0 + c1) / 2.0
    return float(auc)


def calculate_pk_parameters(
    conc_df: pd.DataFrame,
    terminal_points: int = 3,
    auc_method: str = "linear",
    lambda_z_method: str = "best-adjusted-r2",
    clast_method: str = "last-positive",
    auc_end: str = "last-positive",
    lloq: float | None = None,
    blq_rule: str = "zero",
) -> pd.DataFrame:
    """
    Calculate noncompartmental PK parameters per subject/period/treatment.

    Calculated parameters:
        Cmax, Tmax, AUClast, lambda_z, half_life, AUCinf, AUC_extra_pct

    AUClast defaults to linear trapezoids. Lambda_z defaults to
    automatic selection by best adjusted R2 over terminal candidate phases.
    AUCinf defaults to the last positive/measurable concentration, which is
    closer to common Phoenix WinNonlin NCA behavior than using a final zero.
    If lloq is set, concentrations below LLOQ are handled before NCA.
    """
    required = ["subject", "sequence", "period", "treatment", "time", "concentration"]
    validate_columns(conc_df, required, "Concentration-time dataset")

    df = conc_df.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["concentration"] = pd.to_numeric(df["concentration"], errors="coerce")
    df["raw_concentration"] = df["concentration"]
    if lloq is not None:
        if lloq < 0:
            raise ValueError("LLOQ must be non-negative")
        blq_mask = df["concentration"] < lloq
        if blq_rule == "zero":
            df.loc[blq_mask, "concentration"] = 0.0
        elif blq_rule == "missing":
            df.loc[blq_mask, "concentration"] = np.nan
        elif blq_rule == "half-lloq":
            df.loc[blq_mask, "concentration"] = lloq / 2.0
        else:
            raise ValueError(f"Unsupported BLQ rule: {blq_rule}")
        df["BLQ"] = blq_mask
    else:
        df["BLQ"] = False
    df = df.dropna(subset=["time", "concentration"])
    df = df.sort_values(["subject", "period", "treatment", "time"])

    rows: list[dict[str, object]] = []
    group_cols = ["subject", "sequence", "period", "treatment"]

    for keys, profile in df.groupby(group_cols, sort=False):
        subject, sequence, period, treatment = keys
        profile = profile.sort_values("time")
        time = profile["time"].to_numpy(dtype=float)
        concentration = profile["concentration"].to_numpy(dtype=float)

        if auc_end == "last-positive":
            auc_positive_indices = np.flatnonzero(concentration > 0)
            if len(auc_positive_indices) > 0:
                auc_last_idx = int(auc_positive_indices[-1])
                auc_time = time[: auc_last_idx + 1]
                auc_concentration = concentration[: auc_last_idx + 1]
            else:
                auc_time = time
                auc_concentration = concentration
        elif auc_end == "last-scheduled":
            auc_time = time
            auc_concentration = concentration
        else:
            raise ValueError(f"Unsupported AUC end method: {auc_end}")

        if len(auc_time) < 2:
            auclast = np.nan
        elif auc_method == "linear":
            auclast = float(np.trapezoid(auc_concentration, auc_time))
        elif auc_method == "linear-up-log-down":
            auclast = auc_linear_up_log_down(auc_time, auc_concentration)
        else:
            raise ValueError(f"Unsupported AUC method: {auc_method}")

        cmax_idx = int(np.nanargmax(concentration))
        cmax = float(concentration[cmax_idx])
        tmax = float(time[cmax_idx])
        if clast_method == "last-positive":
            positive_indices = np.flatnonzero(concentration > 0)
            if len(positive_indices) == 0:
                clast_idx = len(concentration) - 1
            else:
                clast_idx = int(positive_indices[-1])
        elif clast_method == "last-scheduled":
            clast_idx = len(concentration) - 1
        else:
            raise ValueError(f"Unsupported Clast method: {clast_method}")

        clast = float(concentration[clast_idx])
        tlast = float(time[clast_idx])

        lambda_z, half_life, lambda_z_r2, lambda_z_points = terminal_lambda_z(
            time,
            concentration,
            terminal_points=terminal_points,
            auto_select=lambda_z_method == "best-adjusted-r2",
        )

        if np.isfinite(lambda_z) and lambda_z > 0 and clast > 0:
            auc_extra = clast / lambda_z
            aucinf = auclast + auc_extra
            auc_extra_pct = 100.0 * auc_extra / aucinf if aucinf > 0 else np.nan
        else:
            aucinf = np.nan
            auc_extra_pct = np.nan

        rows.append(
            {
                "subject": subject,
                "sequence": sequence,
                "period": period,
                "treatment": treatment,
                "Cmax": cmax,
                "Tmax": tmax,
                "AUClast": auclast,
                "Clast": clast,
                "Tlast": tlast,
                "Clast_method": clast_method,
                "AUC_end": auc_end,
                "lambda_z": lambda_z,
                "lambda_z_r2": lambda_z_r2,
                "lambda_z_points": lambda_z_points,
                "half_life": half_life,
                "AUCinf": aucinf,
                "AUC_extra_pct": auc_extra_pct,
                "LLOQ": lloq,
                "BLQ_rule": blq_rule,
            }
        )

    return pd.DataFrame(rows)


def _get_patsy_design_info(result):
    """
    Return the patsy DesignInfo behind a formula-fitted model.

    statsmodels < 0.15 exposed it as ``model.data.design_info``. statsmodels
    >= 0.15 removed that attribute, so reconstruct it from the formula and
    frame the model still stores by re-evaluating the right-hand side with
    patsy. Both branches yield an identical DesignInfo (same columns, same
    contrast coding), so the LS-mean construction downstream is unchanged.
    """
    data = result.model.data
    design_info = getattr(data, "design_info", None)
    if design_info is not None:
        return design_info
    formula = data.formula
    frame = data.frame
    rhs = formula.split("~", 1)[1] if "~" in formula else formula
    return patsy.dmatrix(rhs, frame).design_info


def _lsmean_design_vector(
    result,
    data: pd.DataFrame,
    treatment: str,
    treatment_col: str,
) -> pd.Series:
    """
    Build an LS mean vector for one treatment.

    This mirrors PROC MIXED LSMEANS treatment: treatment is fixed to the
    requested level, while sequence and period are averaged equally over their
    observed design levels.
    """
    design_info = _get_patsy_design_info(result)
    sequences = sorted(data["sequence"].dropna().unique())
    periods = sorted(data["period"].dropna().unique())

    rows = [
        {"sequence": sequence, "period": period, treatment_col: treatment}
        for sequence in sequences
        for period in periods
    ]
    design = patsy.build_design_matrices([design_info], pd.DataFrame(rows))[0]
    column_names = list(design_info.column_names)
    mean_series = pd.DataFrame(np.asarray(design), columns=column_names).mean(axis=0)
    # Align by parameter name rather than position: exog column ordering can
    # differ across statsmodels versions, and name-based alignment is
    # order-independent. A hard error here (instead of silent NaNs) guarantees
    # the design and the fitted model stay in lockstep.
    aligned = mean_series.reindex(result.fe_params.index)
    if aligned.isna().any():
        missing = list(result.fe_params.index[aligned.isna()])
        raise ValueError(
            f"LS-mean design matrix is missing columns for parameters: {missing}"
        )
    return pd.Series(np.asarray(aligned, dtype=float), index=result.fe_params.index)


def run_abe_analysis(
    pk_df: pd.DataFrame,
    metric: str,
    test_label: str = "Test",
    reference_label: str = "Reference",
    be_method: str = "anova",
) -> ABEOutput:
    """
    Run FDA-style ABE on one PK metric.

    Model:
        log(PK) = sequence + period + treatment + subject(sequence) + error

    statsmodels MixedLM implementation:
        fixed effects: C(sequence), C(period), C(treatment)
        random intercept groups: sequence:subject

    The random grouping variable is the practical statsmodels equivalent of
    SAS RANDOM subject(sequence) for a standard 2x2 crossover.
    """
    required = ["subject", "sequence", "period", "treatment", metric]
    validate_columns(pk_df, required, "PK dataset")

    data = pk_df[required].copy()

    # Make treatment labels robust to common BE variants (T/R, Test/Ref,
    # TEST/REF, Tablet/Capsule, ...), mirroring be_stats' replicate path.
    # Normalize the treatment column and the requested labels into the
    # canonical {T, R} space, but only adopt the normalization when it keeps
    # the two treatments distinct and present -- arbitrary labels (e.g.
    # product names) would otherwise collapse onto one level, so fall back to
    # the literal labels the caller passed in that case.
    norm_test = _normalize_treatment(test_label)
    norm_ref = _normalize_treatment(reference_label)
    if norm_test != norm_ref:
        normalized = data["treatment"].map(_normalize_treatment)
        levels = sorted(set(normalized))
        if len(levels) == 2 and norm_test in levels and norm_ref in levels:
            data["treatment"] = normalized
            test_label, reference_label = norm_test, norm_ref

    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data = data.dropna(subset=[metric])
    data = data[data[metric] > 0].copy()
    if data.empty:
        raise ValueError(f"No positive, non-missing values found for {metric}")

    data["log_pk"] = np.log(data[metric])
    data["subject_in_sequence"] = (
        data["sequence"].astype(str) + ":" + data["subject"].astype(str)
    )

    if be_method == "anova":
        data["subject_in_sequence"] = data["sequence"].astype(str) + ":" + data["subject"].astype(str)
        model = smf.ols(
            "log_pk ~ C(sequence) + C(subject_in_sequence) + C(period) + C(treatment)",
            data=data,
        )
        result = model.fit()
        term = f"C(treatment)[T.{test_label}]"
        if term not in result.params:
            raise ValueError(
                f"Could not find treatment contrast {term}. "
                f"Check --test-label and --reference-label."
            )
        log_difference = float(result.params[term])
        mse = float(result.mse_resid)
        df_resid = float(result.df_resid)
        n_subjects = float(data["subject_in_sequence"].nunique())
        se = float(np.sqrt(2.0 * mse / n_subjects))
        t_crit = float(stats.t.ppf(0.95, df_resid))
        log_ci_lower = log_difference - t_crit * se
        log_ci_upper = log_difference + t_crit * se
        gmr = float(np.exp(log_difference))
        ci_lower = float(np.exp(log_ci_lower))
        ci_upper = float(np.exp(log_ci_upper))
        passed = FDA_LOWER <= ci_lower and ci_upper <= FDA_UPPER
        return ABEOutput(
            metric=metric,
            log_difference=log_difference,
            log_ci_lower=log_ci_lower,
            log_ci_upper=log_ci_upper,
            gmr=gmr,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            se=se,
            df_resid=df_resid,
            passed=passed,
            method="anova",
        )

    model = smf.mixedlm(
        "log_pk ~ C(sequence) + C(period) + C(treatment)",
        data=data,
        groups=data["subject_in_sequence"],
        re_formula="1",
    )
    last_error: Exception | None = None
    for method in ("lbfgs", "powell", "nm"):
        try:
            result = model.fit(reml=True, method=method)
            break
        except np.linalg.LinAlgError as exc:
            last_error = exc
    else:
        raise RuntimeError("MixedLM failed to converge with lbfgs, powell, and nm") from last_error

    lsm_test = _lsmean_design_vector(result, data, test_label, "treatment")
    lsm_ref = _lsmean_design_vector(result, data, reference_label, "treatment")
    contrast = lsm_test - lsm_ref

    beta = result.fe_params
    cov_beta = result.cov_params().loc[beta.index, beta.index]

    log_difference = float(np.dot(contrast, beta))
    se = float(np.sqrt(np.dot(contrast, np.dot(cov_beta, contrast))))

    # Matches PROC MIXED with DDFM=RESIDUAL.
    df_resid = float(result.df_resid)
    t_crit = float(stats.t.ppf(0.95, df_resid))
    log_ci_lower = log_difference - t_crit * se
    log_ci_upper = log_difference + t_crit * se

    gmr = float(np.exp(log_difference))
    ci_lower = float(np.exp(log_ci_lower))
    ci_upper = float(np.exp(log_ci_upper))
    passed = FDA_LOWER <= ci_lower and ci_upper <= FDA_UPPER

    return ABEOutput(
        metric=metric,
        log_difference=log_difference,
        log_ci_lower=log_ci_lower,
        log_ci_upper=log_ci_upper,
        gmr=gmr,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        se=se,
        df_resid=df_resid,
        passed=passed,
        method="mixedlm",
    )


def print_abe_output(output: ABEOutput) -> None:
    """Print ABE results as ratios and percentages."""
    print(f"\nABE result for {output.metric}")
    print(f"BE method: {output.method}")
    print(f"Log-scale Test - Reference estimate: {output.log_difference:.6f}")
    print(f"Standard error: {output.se:.6f}")
    print(f"Residual df: {output.df_resid:.0f}")
    print(f"GMR (Test/Reference): {output.gmr:.6f} ({output.gmr * 100:.2f}%)")
    print(
        "90% CI: "
        f"{output.ci_lower:.6f} to {output.ci_upper:.6f} "
        f"({output.ci_lower * 100:.2f}% to {output.ci_upper * 100:.2f}%)"
    )
    print("FDA limits: 80.00% to 125.00%")
    print(f"Bioequivalent: {'YES' if output.passed else 'NO'}")


def print_pk_diagnostics(
    pk_df: pd.DataFrame,
    metrics: list[str],
    test_label: str,
    reference_label: str,
) -> None:
    """Print transparent PK summaries before the ABE model."""
    print("\nPK diagnostic summary")
    print(f"Profiles: {len(pk_df)}")
    print(f"Subjects: {pk_df['subject'].nunique()}")

    for metric in metrics:
        if metric not in pk_df.columns:
            continue
        available = pk_df.dropna(subset=[metric]).copy()
        available = available[available[metric] > 0]
        missing_count = len(pk_df) - len(available)
        print(f"\n{metric}")
        print(f"  usable profiles: {len(available)}")
        print(f"  missing/non-positive profiles: {missing_count}")
        if available.empty:
            continue

        for treatment in (reference_label, test_label):
            values = available.loc[available["treatment"] == treatment, metric]
            if values.empty:
                print(f"  {treatment} geometric mean: NA")
                continue
            geometric_mean = float(np.exp(np.mean(np.log(values))))
            arithmetic_mean = float(values.mean())
            print(
                f"  {treatment} geometric mean: {geometric_mean:.6f}; "
                f"arithmetic mean: {arithmetic_mean:.6f}; n={len(values)}"
            )

    if "AUCinf" in pk_df.columns:
        missing_aucinf = pk_df[pk_df["AUCinf"].isna()]
        if not missing_aucinf.empty:
            print("\nProfiles with missing AUCinf")
            cols = ["subject", "sequence", "period", "treatment", "Clast", "lambda_z"]
            print(missing_aucinf[cols].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="PK NCA and FDA-style ABE analysis")
    parser.add_argument("--input", required=True, help="CSV/XLSX input file")
    parser.add_argument("--sheet", default=None, help="Excel sheet name or index")
    parser.add_argument(
        "--mode",
        choices=["nca", "abe", "nca-abe"],
        default="nca-abe",
        help="nca: calculate PK only; abe: analyze existing PK table; nca-abe: both",
    )
    parser.add_argument(
        "--metric",
        default="AUCinf",
        help="PK metric to analyze for ABE, e.g. AUClast, AUCinf, Cmax",
    )
    parser.add_argument(
        "--be-method",
        choices=["anova", "mixedlm"],
        default="anova",
        help="anova matches classic balanced 2x2 SAS/WinNonlin BE tables; mixedlm uses statsmodels MixedLM.",
    )
    parser.add_argument("--test-label", default="TEST")
    parser.add_argument("--reference-label", default="REF")
    parser.add_argument("--terminal-points", type=int, default=3)
    parser.add_argument(
        "--auc-method",
        choices=["linear-up-log-down", "linear"],
        default="linear",
    )
    parser.add_argument(
        "--lambda-z-method",
        choices=["best-adjusted-r2", "last-n-points"],
        default="best-adjusted-r2",
    )
    parser.add_argument(
        "--clast-method",
        choices=["last-positive", "last-scheduled"],
        default="last-positive",
    )
    parser.add_argument(
        "--auc-end",
        choices=["last-positive", "last-scheduled"],
        default="last-positive",
    )
    parser.add_argument("--lloq", type=float, default=None)
    parser.add_argument(
        "--blq-rule",
        choices=["zero", "missing", "half-lloq"],
        default="zero",
    )
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--pk-output", default="pk_parameters.csv")
    args = parser.parse_args()

    sheet_name: str | int | None = args.sheet
    if isinstance(sheet_name, str) and sheet_name.isdigit():
        sheet_name = int(sheet_name)

    input_df = load_table(args.input, sheet_name=sheet_name)

    if args.mode == "nca":
        pk_df = calculate_pk_parameters(
            input_df,
            terminal_points=args.terminal_points,
            auc_method=args.auc_method,
            lambda_z_method=args.lambda_z_method,
            clast_method=args.clast_method,
            auc_end=args.auc_end,
            lloq=args.lloq,
            blq_rule=args.blq_rule,
        )
        pk_df.to_csv(args.pk_output, index=False)
        print(f"Wrote PK parameters to {args.pk_output}")
        if args.diagnostics:
            print_pk_diagnostics(
                pk_df,
                metrics=["AUCinf", "AUClast", "Cmax", "half_life", "lambda_z"],
                test_label=args.test_label,
                reference_label=args.reference_label,
            )
        return

    if args.mode == "abe":
        pk_df = input_df.rename(columns={"PK_metric": args.metric})
    else:
        pk_df = calculate_pk_parameters(
            input_df,
            terminal_points=args.terminal_points,
            auc_method=args.auc_method,
            lambda_z_method=args.lambda_z_method,
            clast_method=args.clast_method,
            auc_end=args.auc_end,
            lloq=args.lloq,
            blq_rule=args.blq_rule,
        )
        pk_df.to_csv(args.pk_output, index=False)
        print(f"Wrote PK parameters to {args.pk_output}")
        if args.diagnostics:
            print_pk_diagnostics(
                pk_df,
                metrics=["AUCinf", "AUClast", "Cmax", "half_life", "lambda_z"],
                test_label=args.test_label,
                reference_label=args.reference_label,
            )

    output = run_abe_analysis(
        pk_df,
        metric=args.metric,
        test_label=args.test_label,
        reference_label=args.reference_label,
        be_method=args.be_method,
    )
    print_abe_output(output)


if __name__ == "__main__":
    main()
