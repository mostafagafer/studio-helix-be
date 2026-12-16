from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abe_pk_analysis import (
    calculate_pk_parameters,
    load_table,
    normalize_columns,
    run_abe_analysis,
)
from be_stats import replicate_be_analysis


DEFAULT_FILE = Path("RawData") / "ETO-Total VolunteerDataInput.xlsx"


st.set_page_config(page_title="Average BE PK/NCA", layout="wide")


@st.cache_data(show_spinner=False)
def read_uploaded_table(uploaded_file, sheet_name):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(uploaded_file)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(uploaded_file, sheet_name=sheet_name)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return normalize_columns(df)


@st.cache_data(show_spinner=False)
def read_default_file(path: str, sheet_name):
    return load_table(path, sheet_name=sheet_name)


def apply_lloq_to_concentrations(
    conc_input: pd.DataFrame,
    lloq_value: float | None,
    blq_rule: str,
) -> pd.DataFrame:
    df = conc_input.copy()
    df["raw_concentration"] = pd.to_numeric(df["concentration"], errors="coerce")
    df["concentration"] = df["raw_concentration"]
    if lloq_value is None:
        df["BLQ"] = False
        return df

    df["BLQ"] = df["concentration"] < lloq_value
    if blq_rule == "zero":
        df.loc[df["BLQ"], "concentration"] = 0.0
    elif blq_rule == "missing":
        df.loc[df["BLQ"], "concentration"] = np.nan
    elif blq_rule == "half-lloq":
        df.loc[df["BLQ"], "concentration"] = lloq_value / 2.0
    else:
        raise ValueError(f"Unsupported BLQ rule: {blq_rule}")
    return df


def terminal_points_for_profile(profile: pd.DataFrame, n_points: int) -> pd.DataFrame:
    """Return the terminal points selected by calculate_pk_parameters."""
    if n_points <= 0:
        return profile.iloc[0:0]

    positive = profile[profile["concentration"] > 0].copy()
    if positive.empty:
        return positive

    cmax_idx = positive["concentration"].idxmax()
    post_cmax = positive.loc[cmax_idx:]
    return post_cmax.tail(int(n_points))


def profile_key(row) -> str:
    return f"{row['subject']}|{row['sequence']}|{row['period']}|{row['treatment']}"


def fit_lambda_z(points: pd.DataFrame) -> tuple[float, float, float, int]:
    t = points["time"].to_numpy(dtype=float)
    c = points["concentration"].to_numpy(dtype=float)
    if len(points) < 3 or np.any(c <= 0):
        return np.nan, np.nan, np.nan, len(points)

    slope, intercept = np.polyfit(t, np.log(c), 1)
    predicted = intercept + slope * t
    observed = np.log(c)
    ss_res = float(np.sum((observed - predicted) ** 2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    lambda_z = -float(slope)
    if lambda_z <= 0:
        return np.nan, np.nan, r2, len(points)
    return lambda_z, float(np.log(2.0) / lambda_z), r2, len(points)


def apply_manual_lambda_selections(
    pk_input: pd.DataFrame,
    conc_input: pd.DataFrame,
    selections: dict[str, list[float]],
) -> pd.DataFrame:
    pk_output = pk_input.copy()
    for idx, row in pk_output.iterrows():
        key = profile_key(row)
        if key not in selections:
            continue

        profile = conc_input[
            (conc_input["subject"] == row["subject"])
            & (conc_input["sequence"] == row["sequence"])
            & (conc_input["period"] == row["period"])
            & (conc_input["treatment"] == row["treatment"])
        ].sort_values("time")
        selected = profile[profile["time"].isin(selections[key])]
        lambda_z, half_life, r2, n_points = fit_lambda_z(selected)

        pk_output.loc[idx, "lambda_z"] = lambda_z
        pk_output.loc[idx, "lambda_z_r2"] = r2
        pk_output.loc[idx, "lambda_z_points"] = n_points
        pk_output.loc[idx, "half_life"] = half_life
        pk_output.loc[idx, "lambda_z_source"] = "manual"

        if np.isfinite(lambda_z) and lambda_z > 0 and row["Clast"] > 0:
            auc_extra = row["Clast"] / lambda_z
            aucinf = row["AUClast"] + auc_extra
            pk_output.loc[idx, "AUCinf"] = aucinf
            pk_output.loc[idx, "AUC_extra_pct"] = 100.0 * auc_extra / aucinf
        else:
            pk_output.loc[idx, "AUCinf"] = np.nan
            pk_output.loc[idx, "AUC_extra_pct"] = np.nan

    if "lambda_z_source" not in pk_output.columns:
        pk_output["lambda_z_source"] = "auto"
    pk_output["lambda_z_source"] = pk_output["lambda_z_source"].fillna("auto")
    return pk_output


_PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def terminal_times_for_profile(
    profile: pd.DataFrame,
    n_points: int,
    manual_times: list[float] | None = None,
) -> list[float]:
    """Resolve the post-Cmax times used for lambda-z for one profile.

    Priority: manual selection > automatic (last ``n_points`` positive
    post-Cmax observations). Times that are not valid positive post-Cmax
    observations are dropped.
    """
    candidates = profile[profile["concentration"] > 0].copy()
    if not candidates.empty:
        cmax_idx = candidates["concentration"].idxmax()
        candidates = candidates.loc[cmax_idx:].copy()
    valid = set(candidates["time"].astype(float).tolist())

    if manual_times is not None:
        chosen = [float(t) for t in manual_times]
    else:
        chosen = terminal_points_for_profile(profile, n_points)["time"].astype(float).tolist()
    return [t for t in chosen if t in valid]


def mean_sd_frame(conc_df: pd.DataFrame, split_by: str) -> pd.DataFrame:
    """Mean / SD / CV% / N of concentration per time point within each group."""
    group_cols = ["treatment"]
    if split_by == "Treatment + Period":
        group_cols.append("period")
    elif split_by == "Treatment + Sequence":
        group_cols.append("sequence")
    grp = conc_df.groupby(group_cols + ["time"], dropna=False)["concentration"]
    out = grp.agg(n="count", mean="mean", sd=lambda s: s.std(ddof=1)).reset_index()
    out["cv_pct"] = np.where(out["mean"] > 0, out["sd"] / out["mean"] * 100.0, np.nan)
    return out.sort_values(group_cols + ["time"]).reset_index(drop=True)


def mean_profile_plot(
    stats: pd.DataFrame,
    split_cols: list[str],
    scale: str,
    band_mode: str,
    title: str,
):
    """Mean concentration-time profile with SD band / error bars per group."""
    fig = go.Figure()
    y_log = scale == "Log"
    for i, (keys, grp) in enumerate(stats.groupby(split_cols, dropna=False)):
        if not isinstance(keys, tuple):
            keys = (keys,)
        label = " | ".join(str(v) for v in keys)
        color = _PALETTE[i % len(_PALETTE)]
        grp = grp.sort_values("time")
        fig.add_trace(
            go.Scatter(
                x=grp["time"],
                y=grp["mean"],
                mode="lines+markers",
                name=f"{label} — mean",
                line=dict(color=color),
                marker=dict(size=6, color=color),
            )
        )
        if band_mode == "± SD band":
            upper = grp["mean"] + grp["sd"]
            lower = grp["mean"] - grp["sd"]
            if y_log:
                positive_upper = upper[upper > 0]
                floor = float(positive_upper.min()) / 100.0 if len(positive_upper) else 1e-6
                lower = np.clip(lower, max(floor, 1e-6), None)
            fig.add_trace(
                go.Scatter(
                    x=grp["time"], y=upper, mode="lines", name=f"{label} +SD",
                    line=dict(width=0, color=color), showlegend=False, hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=grp["time"], y=lower, mode="lines", name=f"{label} ± SD",
                    fill="tonexty", fillcolor=_rgba(color, 0.15),
                    line=dict(width=0, color=color), showlegend=False,
                )
            )
        elif band_mode == "SD error bars":
            fig.add_trace(
                go.Scatter(
                    x=grp["time"], y=grp["mean"], mode="markers",
                    name=f"{label} — mean ± SD",
                    marker=dict(size=7, color=color),
                    error_y=dict(type="data", array=grp["sd"], visible=True, thickness=1.5, width=4),
                )
            )
    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Concentration" + (" (log scale)" if y_log else ""),
        yaxis_type="log" if y_log else "linear",
        hovermode="x unified",
        height=520,
    )
    return fig


def subject_profiles_plot(
    profiles: dict[str, pd.DataFrame],
    terminal_times: dict[str, list[float]],
    scale: str,
    highlight_elim: bool,
    title: str,
):
    """All profiles of one subject, with optional elimination-phase highlight.

    Each profile is drawn in its own color; when ``highlight_elim`` is set the
    lambda-z points are marked with open circles, the terminal log-linear fit
    is drawn dashed, and the extrapolation region is shaded.
    """
    fig = go.Figure()
    y_log = scale == "Log"
    all_times = [float(t) for prof in profiles.values() for t in prof["time"]]
    for i, (label, prof) in enumerate(profiles.items()):
        color = _PALETTE[i % len(_PALETTE)]
        prof = prof.sort_values("time")
        fig.add_trace(
            go.Scatter(
                x=prof["time"], y=prof["concentration"], mode="lines+markers",
                name=label, line=dict(color=color), marker=dict(size=7, color=color),
            )
        )
        if "BLQ" in prof.columns and bool(prof["BLQ"].any()):
            blq = prof[prof["BLQ"]]
            fig.add_trace(
                go.Scatter(
                    x=blq["time"], y=blq["concentration"], mode="markers",
                    showlegend=False, marker=dict(size=9, symbol="x", color=color),
                )
            )
        if highlight_elim:
            t_sel = [float(t) for t in terminal_times.get(label, [])]
            if t_sel:
                sel = prof[prof["time"].isin(t_sel)]
                fig.add_trace(
                    go.Scatter(
                        x=sel["time"], y=sel["concentration"], mode="markers",
                        name="lambda-z points" if i == 0 else None,
                        showlegend=(i == 0),
                        marker=dict(size=12, symbol="circle-open", line=dict(width=2.5, color=color)),
                    )
                )
                t_arr = sel["time"].to_numpy(dtype=float)
                c_arr = sel["concentration"].to_numpy(dtype=float)
                pos = c_arr > 0
                if int(pos.sum()) >= 2:
                    slope, intercept = np.polyfit(t_arr[pos], np.log(c_arr[pos]), 1)
                    t_line = np.linspace(float(t_arr.min()), max(all_times) * 1.05, 80)
                    fig.add_trace(
                        go.Scatter(
                            x=t_line, y=np.exp(intercept + slope * t_line), mode="lines",
                            name="terminal log-linear fit" if i == 0 else None,
                            showlegend=(i == 0),
                            line=dict(dash="dash", color=color),
                        )
                    )
    if highlight_elim and all_times:
        elim_starts = [min(terminal_times[l]) for l in terminal_times if terminal_times.get(l)]
        if elim_starts:
            fig.add_vrect(
                x0=min(elim_starts), x1=max(all_times) * 1.02,
                fillcolor="rgba(120,120,120,0.10)", line_width=0, layer="below",
            )
    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Concentration" + (" (log scale)" if y_log else ""),
        yaxis_type="log" if y_log else "linear",
        hovermode="x unified",
        height=520,
    )
    return fig


def abe_result_frame(
    pk_df: pd.DataFrame, metrics: list[str], be_method: str, nti: bool = False
) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        if metric not in pk_df.columns:
            continue
        if be_method.startswith("replicate"):
            out = replicate_be_analysis(
                pk_df,
                metric,
                nti=nti,
                test_label="TEST",
                reference_label="REF",
            )
            # Row shown reflects the result that decides the verdict:
            # RSABE (replicate designs) > NTI > unscaled ABE (2x2 / TRT-RTR).
            if out.hvd is not None:
                res = out.hvd
                method = (
                    "RSABE mixed scaling -> RSABE"
                    if res.branch == "rsabe"
                    else "RSABE mixed scaling -> unscaled ABE"
                )
            elif out.nti is not None:
                res = out.nti
                method = "RSABE-NTI (Appendix F)"
            else:
                res = out.unscaled
                method = "Unscaled ABE (TOST)"
            df_val = getattr(res, "df_I", getattr(res, "df", float("nan")))
            rows.append(
                {
                    "Parameter": metric,
                    "Design": out.design,
                    "Method": method,
                    "GMR %": res.gmr * 100,
                    "90% CI lower %": res.ci_lower * 100,
                    "90% CI upper %": res.ci_upper * 100,
                    "SE": res.stderr,
                    "df": df_val,
                    "CVwR %": getattr(res, "cv_wR_pct", float("nan")),
                    "BE": "YES" if out.passed else "NO",
                }
            )
            continue
        result = run_abe_analysis(
            pk_df,
            metric=metric,
            test_label="TEST",
            reference_label="REF",
            be_method=be_method,
        )
        rows.append(
            {
                "Parameter": metric,
                "GMR %": result.gmr * 100,
                "90% CI lower %": result.ci_lower * 100,
                "90% CI upper %": result.ci_upper * 100,
                "SE": result.se,
                "df": result.df_resid,
                "BE": "YES" if result.passed else "NO",
            }
        )
    return pd.DataFrame(rows)


st.title("Average Bioequivalence PK/NCA")

with st.sidebar:
    st.header("Input")
    uploaded = st.file_uploader(
        "Concentration-time file", type=["csv", "xlsx", "xls"], key="file_uploader"
    )
    sheet_name = st.text_input("Sheet", value="0", key="sheet_name")

    st.header("NCA Settings")
    lloq_value = st.number_input("LLOQ", min_value=0.0, value=0.0, step=0.01, key="lloq")
    blq_rule = st.selectbox("BLQ rule", ["zero", "missing", "half-lloq"], index=0, key="blq_rule")
    auc_method = st.selectbox("AUC method", ["linear", "linear-up-log-down"], index=0, key="auc_method")
    auc_end = st.selectbox("AUC end", ["last-positive", "last-scheduled"], index=0, key="auc_end")
    clast_method = st.selectbox("Clast method", ["last-positive", "last-scheduled"], index=0, key="clast_method")
    lambda_z_method = st.selectbox(
        "Lambda-z method", ["best-adjusted-r2", "last-n-points"], index=0, key="lambda_z_method"
    )
    terminal_points = st.number_input("Minimum terminal points", 3, 10, 3, 1, key="terminal_points")

    st.header("BE Settings")
    be_method = st.selectbox(
        "BE method",
        ["anova", "mixedlm", "replicate (FDA May 2026)"],
        index=2,
        key="be_method",
        help=(
            "replicate: auto-dispatch per FDA BE guidance (May 2026). "
            "2x2 and TRT/RTR -> unscaled ABE (TOST); partial or full "
            "4-period replicate -> RSABE mixed scaling. anova/mixedlm: "
            "classic 2x2 crossover TOST on log scale (WinNonlin/SAS "
            "PROC MIXED convention; adjusts for period and sequence)."
        ),
    )
    nti = False
    if be_method.startswith("replicate"):
        nti = st.checkbox("Narrow therapeutic index (NTI)", value=False, key="nti")
        st.caption(
            "NTI pathway (Appendix F) requires a full 4-period replicate "
            "design; otherwise the mixed-scaling RSABE branch is used."
        )


sheet_arg: str | int = int(sheet_name) if sheet_name.isdigit() else sheet_name

if uploaded is not None:
    try:
        conc_df = read_uploaded_table(uploaded, sheet_arg)
        source_label = uploaded.name
    except Exception as exc:
        st.error(f"Could not load uploaded file: {exc}")
        st.stop()
elif DEFAULT_FILE.exists():
    try:
        conc_df = read_default_file(str(DEFAULT_FILE), sheet_arg)
        source_label = str(DEFAULT_FILE)
    except Exception as exc:
        st.error(f"Could not load default input: {exc}")
        st.stop()
else:
    st.info(
        "**Upload concentration-time data to begin.** Use the *Concentration-time file* "
        "uploader in the sidebar (CSV or XLSX with columns `subject`, `sequence`, `period`, "
        "`treatment`, `time`, `concentration`)."
    )
    st.stop()

required_cols = {"subject", "sequence", "period", "treatment", "time", "concentration"}
missing_cols = required_cols - set(conc_df.columns)
if missing_cols:
    st.error(f"Missing required columns: {sorted(missing_cols)}")
    st.stop()

st.caption(f"Loaded: {source_label}")

if "manual_lambda" not in st.session_state:
    st.session_state.manual_lambda = {}
if "pk_df" not in st.session_state:
    st.session_state.pk_df = None
if "auto_pk_df" not in st.session_state:
    st.session_state.auto_pk_df = None
if "analysis_conc_df" not in st.session_state:
    st.session_state.analysis_conc_df = None
if "calculated_nca_signature" not in st.session_state:
    st.session_state.calculated_nca_signature = None

active_lloq = float(lloq_value) if float(lloq_value) > 0 else None
current_nca_settings_signature = (
    active_lloq,
    blq_rule,
    auc_method,
    auc_end,
    clast_method,
    lambda_z_method,
    int(terminal_points),
)

if st.button("Calculate NCA", type="primary"):
    analysis_conc_df = apply_lloq_to_concentrations(conc_df, active_lloq, blq_rule)
    auto_pk_df = calculate_pk_parameters(
        conc_df,
        terminal_points=int(terminal_points),
        auc_method=auc_method,
        lambda_z_method=lambda_z_method,
        clast_method=clast_method,
        auc_end=auc_end,
        lloq=active_lloq,
        blq_rule=blq_rule,
    )
    st.session_state.manual_lambda = {}
    st.session_state.analysis_conc_df = analysis_conc_df
    st.session_state.auto_pk_df = auto_pk_df
    st.session_state.pk_df = auto_pk_df.copy()
    st.session_state.calculated_nca_signature = current_nca_settings_signature
    st.success("NCA calculated.")

if st.session_state.pk_df is None or st.session_state.analysis_conc_df is None:
    st.info("Set LLOQ/NCA settings, then click Calculate NCA.")
    st.stop()

if st.session_state.calculated_nca_signature != current_nca_settings_signature:
    st.warning("NCA settings changed. Click Calculate NCA again to apply them.")

pk_df = st.session_state.pk_df.copy()
analysis_conc_df = st.session_state.analysis_conc_df.copy()

summary_cols = ["Cmax", "Tmax", "AUClast", "AUCinf", "half_life", "lambda_z"]
top = st.columns(4)
top[0].metric("Subjects", int(pk_df["subject"].nunique()))
top[1].metric("Profiles", len(pk_df))
top[2].metric("Sequences", ", ".join(map(str, sorted(pk_df["sequence"].unique()))))
top[3].metric("Treatments", ", ".join(map(str, sorted(pk_df["treatment"].unique()))))

tab_mean, tab_subject, tab_pk, tab_be = st.tabs(
    ["Mean profiles ± SD", "Subject profiles", "PK parameters", "Average BE"]
)

# ------------------------------------------------------------- mean ± SD
with tab_mean:
    st.caption(
        "Population-average concentration–time profiles: mean ± SD across every subject "
        "observation at each nominal time, grouped by treatment. Switch the Y axis to log "
        "to compare terminal slopes; the SD band is clipped at a small positive floor on "
        "the log scale."
    )
    ctl1, ctl2, ctl3 = st.columns(3)
    with ctl1:
        split_by = st.selectbox(
            "Split groups by",
            ["Treatment", "Treatment + Period", "Treatment + Sequence"],
            key="mean_split_by",
        )
    with ctl2:
        mean_scale = st.radio(
            "Y scale", ["Linear", "Log"], horizontal=True, key="mean_scale"
        )
    with ctl3:
        band_mode = st.selectbox(
            "Variability display",
            ["± SD band", "SD error bars", "Mean only"],
            key="mean_band_mode",
        )
    split_cols_map = {
        "Treatment": ["treatment"],
        "Treatment + Period": ["treatment", "period"],
        "Treatment + Sequence": ["treatment", "sequence"],
    }
    split_cols = split_cols_map[split_by]
    mean_stats = mean_sd_frame(analysis_conc_df, split_by)
    st.plotly_chart(
        mean_profile_plot(
            mean_stats,
            split_cols,
            mean_scale,
            band_mode,
            f"Mean concentration ± SD — {split_by.lower()}",
        ),
        width="stretch",
    )
    with st.expander("Descriptive table (N, mean, SD, CV% per time point)"):
        st.dataframe(mean_stats, width="stretch", hide_index=True)

# ------------------------------------------------------- subject profiles
with tab_subject:
    st.caption(
        "Inspect individual volunteers: select a subject to plot all of their profiles "
        "(one per period), toggle the elimination-phase highlight, switch to a log axis, "
        "and review raw, BLQ-rule-adjusted and log10-transformed concentrations."
    )
    subjects = sorted(analysis_conc_df["subject"].dropna().unique())
    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        selected_subject = st.selectbox("Subject", subjects, key="subject_selector")
        subj_scale = st.radio(
            "Y scale", ["Linear", "Log"], horizontal=True, key="subject_scale"
        )
        highlight_elim = st.checkbox(
            "Highlight elimination phase", value=True, key="subject_elim"
        )
    subj_conc = analysis_conc_df[
        analysis_conc_df["subject"] == selected_subject
    ].sort_values(["period", "time"])
    subj_pk = pk_df[pk_df["subject"] == selected_subject].sort_values("period")
    subj_periods = sorted(subj_pk["period"].unique())
    with ctrl2:
        visible_periods = st.multiselect(
            "Periods to plot",
            subj_periods,
            default=subj_periods,
            key=f"periods_{selected_subject}",
        )

    profiles: dict[str, pd.DataFrame] = {}
    terminal_times: dict[str, list[float]] = {}
    label_to_row: dict[str, pd.Series] = {}
    for _, r in subj_pk.iterrows():
        if r["period"] not in visible_periods:
            continue
        label = f"Period {r['period']} ({r['treatment']})"
        prof = subj_conc[
            (subj_conc["period"] == r["period"])
            & (subj_conc["treatment"] == r["treatment"])
        ]
        key = profile_key(r)
        manual = st.session_state.manual_lambda.get(key)
        n_pts = (
            int(r["lambda_z_points"])
            if pd.notna(r.get("lambda_z_points"))
            else int(terminal_points)
        )
        profiles[label] = prof
        terminal_times[label] = terminal_times_for_profile(
            prof, n_pts, manual_times=manual
        )
        label_to_row[label] = r

    if profiles:
        st.plotly_chart(
            subject_profiles_plot(
                profiles,
                terminal_times,
                subj_scale,
                highlight_elim,
                f"Subject {selected_subject} — concentration–time profiles",
            ),
            width="stretch",
        )
    else:
        st.info("No profiles match the current period selection.")

    st.subheader("PK parameters for this subject")
    pk_show_cols = [
        c
        for c in [
            "period", "treatment", "sequence", "Cmax", "Tmax", "AUClast", "AUCinf",
            "Clast", "Tlast", "lambda_z", "lambda_z_r2", "lambda_z_points", "half_life",
        ]
        if c in subj_pk.columns
    ]
    st.dataframe(subj_pk[pk_show_cols], width="stretch", hide_index=True)

    st.subheader("Concentrations (raw, BLQ-rule-adjusted, log10)")
    conc_tbl = subj_conc[
        ["period", "treatment", "time", "raw_concentration", "concentration", "BLQ"]
    ].copy()
    conc_tbl["log10(conc)"] = np.log10(
        conc_tbl["concentration"].where(conc_tbl["concentration"] > 0)
    )
    conc_tbl["used for λz"] = [
        float(t) in terminal_times.get(f"Period {p} ({trt})", [])
        for p, trt, t in zip(
            conc_tbl["period"], conc_tbl["treatment"], conc_tbl["time"]
        )
    ]
    # One table per treatment (Test and Ref), shown side by side.
    treatments_present = sorted(conc_tbl["treatment"].dropna().unique())
    trt_cols = st.columns(len(treatments_present))
    for col, trt in zip(trt_cols, treatments_present):
        with col:
            st.markdown(f"**{trt}**")
            st.dataframe(
                conc_tbl[conc_tbl["treatment"] == trt].drop(columns=["treatment"]),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Select / deselect elimination (lambda-z) points"):
        st.caption(
            "Tick the points that belong to the terminal elimination phase for one "
            "profile, then Save. At least 3 points are required. Saving recomputes "
            "lambda-z, half-life and AUCinf for that profile."
        )
        if profiles:
            edit_label = st.selectbox(
                "Profile to edit",
                list(profiles.keys()),
                key=f"edit_label_{selected_subject}",
            )
            r_edit = label_to_row[edit_label]
            edit_key = profile_key(r_edit)
            prof_edit = profiles[edit_label]
            candidates = prof_edit[prof_edit["concentration"] > 0].copy()
            if not candidates.empty:
                cmax_idx = candidates["concentration"].idxmax()
                candidates = candidates.loc[cmax_idx:].copy()
            edit_cols = ["time", "raw_concentration", "concentration", "BLQ"]
            edit_df = candidates[
                [c for c in edit_cols if c in candidates.columns]
            ].copy()
            edit_df["Use for lambda-z"] = edit_df["time"].isin(
                terminal_times.get(edit_label, [])
            )
            edited = st.data_editor(
                edit_df,
                hide_index=True,
                width="stretch",
                disabled=["time", "raw_concentration", "concentration", "BLQ"],
                column_config={
                    "Use for lambda-z": st.column_config.CheckboxColumn(
                        "Use", help="Terminal elimination point used for lambda-z"
                    )
                },
                key=f"lambda_editor_{edit_key}",
            )
            b1, b2 = st.columns(2)
            if b1.button("Save lambda-z selection", key=f"save_{edit_key}"):
                chosen = edited.loc[edited["Use for lambda-z"], "time"].astype(float).tolist()
                if len(chosen) < 3:
                    st.error("Select at least 3 positive terminal points.")
                else:
                    st.session_state.manual_lambda[edit_key] = chosen
                    st.session_state.pk_df = apply_manual_lambda_selections(
                        st.session_state.auto_pk_df,
                        st.session_state.analysis_conc_df,
                        st.session_state.manual_lambda,
                    )
                    st.rerun()
            if b2.button("Reset to automatic", key=f"reset_{edit_key}"):
                st.session_state.manual_lambda.pop(edit_key, None)
                st.session_state.pk_df = apply_manual_lambda_selections(
                    st.session_state.auto_pk_df,
                    st.session_state.analysis_conc_df,
                    st.session_state.manual_lambda,
                )
                st.rerun()

with tab_pk:
    st.caption(
        "Per-profile PK parameters. Toggle the log10 view for visual comparison across "
        "magnitudes; BE statistics always use the raw scale (models are fit on log "
        "values internally)."
    )
    log_view = st.checkbox("Show log10-transformed values", value=False, key="pk_log_view")
    show_pk_df = pk_df.copy()
    if log_view:
        for col in ("Cmax", "AUClast", "AUCinf", "Clast"):
            if col in show_pk_df.columns:
                show_pk_df[col] = np.log10(
                    show_pk_df[col].where(show_pk_df[col] > 0)
                )
        st.caption(
            "Displayed values are log10 of the raw parameters (positive values only)."
        )
    st.dataframe(show_pk_df, width="stretch")
    st.download_button(
        "Download PK parameters CSV",
        pk_df.to_csv(index=False).encode("utf-8"),
        "pk_parameters.csv",
        "text/csv",
    )

with tab_be:
    st.write("Click the button after reviewing PK profiles and lambda-z points.")
    selected_metrics = st.multiselect(
        "BE parameters",
        [metric for metric in summary_cols if metric in pk_df.columns],
        default=["Cmax", "AUClast", "AUCinf"],
        key="be_metrics",
    )
    if st.button("Calculate Bioequivalence", type="primary"):
        try:
            result_df = abe_result_frame(pk_df, selected_metrics, be_method, nti=nti)
            formats = {
                "GMR %": "{:.4f}",
                "90% CI lower %": "{:.4f}",
                "90% CI upper %": "{:.4f}",
                "SE": "{:.6f}",
                "df": "{:.0f}",
                "CVwR %": "{:.2f}",
            }
            formats = {k: v for k, v in formats.items() if k in result_df.columns}
            st.dataframe(
                result_df.style.format(formats),
                width="stretch",
            )
        except Exception as exc:
            st.error(f"BE calculation failed: {exc}")
