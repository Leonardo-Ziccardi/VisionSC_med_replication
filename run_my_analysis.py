"""
Replicates the VisionSC_med LMM and PCA pipeline (Run Analysis.py) as well
as the Sparse PCA on standardized ON-OFF differences, heatmap (Fig. 1c),
radar plots (Fig. 1d-i), and cross-task loading correlations (Fig. 1j-l)
described in Lange et al. (npj Parkinson's Disease, 2025).
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.font_manager import FontProperties
from scipy.stats import pearsonr
from sklearn.decomposition import PCA, SparsePCA
from sklearn.preprocessing import StandardScaler
from statsmodels.formula.api import mixedlm
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Exact top-to-bottom order and labels from Fig. 1a-b of Lange et al. (2025)
PAPER_VAR_ORDER = [
    ("meanamplitude", "Mean Amplitude"),
    ("meanspeed", "Mean Speed"),
    ("meanrmsvelocity", "Mean RMS Velocity"),
    ("meanopeningspeed", "Mean Opening Speed"),
    ("meanclosingspeed", "Mean Closing Speed"),
    ("meancycleduration", "Mean Cycle Duration"),
    ("rate", "Frequency"),
    ("amplitudedecay", "Amplitude Decay"),
    ("velocitydecay", "Velocity Decay"),
    ("ratedecay", "Rate Decay"),
    ("stdamplitude", "SD of Amplitude"),
    ("stdspeed", "SD of Speed"),
    ("stdrmsvelocity", "SD of RMS Velocity"),
    ("stdopeningspeed", "SD of Opening Speed"),
    ("stdclosingspeed", "SD of Closing Speed"),
    ("stdcycleduration", "SD of Cycle Duration"),
    ("rangecycleduration", "Range of Cycle Duration"),
    ("cvamplitude", "CV of Amplitude"),
    ("cvcycleduration", "CV of Cycle Duration"),
    ("cvspeed", "CV of Speed"),
]

KINEMATIC_VARS = [v[0] for v in PAPER_VAR_ORDER]
DISPLAY_LABELS = dict(PAPER_VAR_ORDER)

# 17 variables arranged clockwise as in Fig. 1d-i radar plots
RADAR_VARS = [
    "meanamplitude",
    "meanspeed",
    "meanrmsvelocity",
    "meanopeningspeed",
    "meanclosingspeed",
    "meancycleduration",
    "rate",
    "stdamplitude",
    "stdspeed",
    "stdrmsvelocity",
    "stdopeningspeed",
    "stdclosingspeed",
    "stdcycleduration",
    "rangecycleduration",
    "cvamplitude",
    "cvcycleduration",
    "cvspeed",
]


def format_p_value(p):
    """Formats p-values for publication."""
    if p < 1e-10:
        return "<1e-10"
    elif p < 0.001:
        return f"{p:.2e}"
    else:
        return f"{p:.3f}"


def fit_mixedlm(formula, data, groups, max_retries=4):
    """Fit a MixedLM model, retrying failed or singular optimizers."""
    optimizers = ["lbfgs", "cg", "bfgs", "powell"]
    attempts = min(max_retries, len(optimizers))
    last_error = None

    for optimizer in optimizers[:attempts]:
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always")
            try:
                model = mixedlm(formula, data, groups=groups)
                result = model.fit(method=optimizer)
            except (np.linalg.LinAlgError, ValueError, RuntimeError) as error:
                result = None
                last_error = error

        messages = [str(item.message) for item in fit_warnings]
        singular_covariance = any(
            "Random effects covariance is singular" in message for message in messages
        )
        convergence_failure = any(
            issubclass(item.category, ConvergenceWarning)
            and "MLE may be on the boundary of the parameter space" not in message
            for item, message in zip(fit_warnings, messages)
        )

        if (
            result is not None
            and result.converged
            and not singular_covariance
            and not convergence_failure
        ):
            # A boundary variance is valid when the optimizer itself converged.
            for item, message in zip(fit_warnings, messages):
                is_boundary_estimate = (
                    issubclass(item.category, ConvergenceWarning)
                    and "MLE may be on the boundary of the parameter space" in message
                )
                if not is_boundary_estimate:
                    warnings.warn_explicit(
                        item.message,
                        item.category,
                        item.filename,
                        item.lineno,
                    )
            return result

        if result is not None and not result.converged:
            last_error = RuntimeError(
                f"{optimizer} did not converge for formula {formula!r}"
            )

        for item, message in zip(fit_warnings, messages):
            is_known_retry_warning = (
                "Random effects covariance is singular" in message
                or issubclass(item.category, ConvergenceWarning)
            )
            if not is_known_retry_warning:
                warnings.warn_explicit(
                    item.message,
                    item.category,
                    item.filename,
                    item.lineno,
                )

    warnings.warn(
        f"MixedLM failed to converge after {attempts} optimizers "
        f"for formula {formula!r}: {last_error}",
        RuntimeWarning,
        stacklevel=2,
    )
    return None


def analyze_lmm_and_standard_pca(input_file_path, task_label, output_folder):
    """Run individual variable and standard PCA LMMs."""
    print(f"\n=== [1/2] LMM & Standard PCA: {task_label} ===")
    df = pd.read_csv(input_file_path, delimiter=";", decimal=".")
    df.columns = [col.replace(" ", "_") for col in df.columns]

    condition_var = "Condition_MED"
    kinematic_vars = [v for v in KINEMATIC_VARS if v in df.columns]

    condition_mapping = {"OFF": "OFF", "ON": "ON"}
    df[condition_var] = (
        df[condition_var].astype(str).str.upper().str.strip().map(condition_mapping)
    )
    df = df.dropna(subset=["Patient_ID", condition_var, "Age_at_Visit"]).copy()
    df["Age_at_Visit"] = pd.to_numeric(df["Age_at_Visit"], errors="coerce")

    numeric_kinematic_df = df[kinematic_vars].apply(pd.to_numeric, errors="coerce")
    percentiles_99 = numeric_kinematic_df.quantile(0.99)

    # --- Standard PCA + LMM ---
    df_pca = df.dropna(subset=kinematic_vars + ["Age_at_Visit"]).copy()
    for var in kinematic_vars:
        df_pca[var] = pd.to_numeric(df_pca[var], errors="coerce")
        df_pca = df_pca[df_pca[var] <= percentiles_99[var]]

    if len(df_pca) >= len(kinematic_vars) + 1:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_pca[kinematic_vars])
        pca = PCA()
        pcs = pca.fit_transform(scaled_data)
        pc_cols = [f"PC{i+1}" for i in range(pcs.shape[1])]

        loadings = pd.DataFrame(
            pca.components_.T, columns=pc_cols, index=kinematic_vars
        )
        loadings.to_csv(
            os.path.join(output_folder, f"my_PCA_Loadings_{task_label}.csv")
        )

        df_pca_scores = pd.DataFrame(pcs, columns=pc_cols, index=df_pca.index)
        df_pca_full = pd.concat(
            [
                df_pca[["Patient_ID", condition_var, "Age_at_Visit"]],
                df_pca_scores,
            ],
            axis=1,
        )

        pca_lme_results = []
        for pc in pc_cols[:5]:
            formula = (
                f"{pc} ~ C({condition_var}, Treatment(reference='OFF')) + "
                "Age_at_Visit"
            )
            res = fit_mixedlm(formula, df_pca_full, groups=df_pca_full["Patient_ID"])
            param_name = f"C({condition_var}, Treatment(reference='OFF'))[T.ON]"
            if res and param_name in res.params:
                conf = res.conf_int().loc[param_name]
                pca_lme_results.append(
                    {
                        "Principal_Component": pc,
                        "Coefficient": round(res.params[param_name], 3),
                        "P_Value": res.pvalues[param_name],
                        "P_Value_Formatted": format_p_value(res.pvalues[param_name]),
                        "CI_Lower": round(conf[0], 3),
                        "CI_Upper": round(conf[1], 3),
                        "Data_Points_Analyzed": len(df_pca_full),
                    }
                )

        if pca_lme_results:
            pca_res_df = pd.DataFrame(pca_lme_results)
            alpha_pca = 0.05 / len(pca_res_df)
            pca_res_df["Bonferroni_Alpha"] = alpha_pca
            pca_res_df["Significant_Bonferroni"] = np.where(
                pca_res_df["P_Value"] < alpha_pca, "Yes", "No"
            )
            pca_res_df.to_csv(
                os.path.join(output_folder, f"my_PCA_LME_Results_{task_label}.csv"),
                index=False,
            )

    # --- Individual Variable LMMs ---
    indiv_results = []
    for var in kinematic_vars:
        df_var = df.dropna(subset=[var, "Age_at_Visit"]).copy()
        df_var[var] = pd.to_numeric(df_var[var], errors="coerce")
        df_var = df_var[df_var[var] <= percentiles_99[var]]

        if len(df_var) < 5 or df_var[condition_var].nunique() < 2:
            continue

        baseline_mean = df_var[df_var[condition_var] == "OFF"][var].mean()
        formula = (
            f"{var} ~ C({condition_var}, Treatment(reference='OFF')) + " "Age_at_Visit"
        )
        res = fit_mixedlm(formula, df_var, groups=df_var["Patient_ID"])
        param_name = f"C({condition_var}, Treatment(reference='OFF'))[T.ON]"

        if res and param_name in res.params:
            coeff = res.params[param_name]
            pval = res.pvalues[param_name]
            conf = res.conf_int().loc[param_name]
            pct_change = (coeff / baseline_mean) * 100 if baseline_mean != 0 else np.nan
            pct_ci_low = (
                (conf[0] / baseline_mean) * 100 if baseline_mean != 0 else np.nan
            )
            pct_ci_high = (
                (conf[1] / baseline_mean) * 100 if baseline_mean != 0 else np.nan
            )

            indiv_results.append(
                {
                    "Variable": var,
                    "Coefficient": round(coeff, 4),
                    "Percentage_Change": round(pct_change, 2),
                    "Pct_Change_CI_Lower": round(pct_ci_low, 2),
                    "Pct_Change_CI_Upper": round(pct_ci_high, 2),
                    "P_Value": pval,
                    "P_Value_Formatted": format_p_value(pval),
                    "CI_Lower": round(conf[0], 4),
                    "CI_Upper": round(conf[1], 4),
                    "Data_Points_Analyzed": len(df_var),
                }
            )

    if indiv_results:
        res_df = pd.DataFrame(indiv_results)
        alpha_indiv = 0.05 / len(res_df)
        res_df["Bonferroni_Alpha"] = alpha_indiv
        res_df["Significant_Bonferroni"] = np.where(
            res_df["P_Value"] < alpha_indiv, "Yes", "No"
        )
        res_df.to_csv(
            os.path.join(output_folder, f"my_LMM_Results_{task_label}.csv"),
            index=False,
        )
        print(
            f"  Saved LMM results ({len(res_df)} variables, "
            f"Bonferroni alpha={alpha_indiv:.5f})."
        )
        return res_df
    return None


def align_sparse_pca_domains(loadings_df):
    """
    Orders and orients Sparse PCA components consistently with Lange et al.
    (2025):
      - PC1 (Movement Speed): positive loading on meanspeed
      - PC2 (Performance Consistency): positive loading on stdspeed
      - PC3 (Movement Timing & Scale): positive loading on meancycleduration
    """
    cols = list(loadings_df.columns)
    speed_col = loadings_df.loc["meanspeed"].abs().idxmax()
    rem = [c for c in cols if c != speed_col]
    cons_col = loadings_df.loc["stdspeed", rem].abs().idxmax()
    time_col = next(c for c in rem if c != cons_col)

    aligned = pd.DataFrame(index=loadings_df.index)
    aligned["PC1_Speed"] = loadings_df[speed_col] * (
        1 if loadings_df.loc["meanspeed", speed_col] >= 0 else -1
    )
    aligned["PC2_Consistency"] = loadings_df[cons_col] * (
        1 if loadings_df.loc["stdspeed", cons_col] >= 0 else -1
    )
    aligned["PC3_Timing_Scale"] = loadings_df[time_col] * (
        1 if loadings_df.loc["meancycleduration", time_col] >= 0 else -1
    )
    return aligned


def analyze_sparse_pca_on_diff(input_file_path, task_label, output_folder):
    """
    Replicates the paper's Sparse PCA (alpha=1) on standardized ON - OFF
    differences paired by (Patient_ID, Hand_Condition), after removing
    outliers above the 99th percentile across kinematic variables, aligned by domain.
    """
    print(f"=== [2/2] Sparse PCA (ON - OFF Diff): {task_label} ===")
    df = pd.read_csv(input_file_path, delimiter=";", decimal=".")
    df.columns = [col.replace(" ", "_") for col in df.columns]
    df["Condition_MED"] = df["Condition_MED"].astype(str).str.upper().str.strip()

    kinematic_vars = [v for v in KINEMATIC_VARS if v in df.columns]
    for v in kinematic_vars:
        df[v] = pd.to_numeric(df[v], errors="coerce")

    # Joint 99th percentile outlier removal (matching df_filtered_pca in Run Analysis.py)
    percentiles_99 = df[kinematic_vars].quantile(0.99)
    for v in kinematic_vars:
        df = df.dropna(subset=[v])
        df = df[df[v] <= percentiles_99[v]]

    df_off = df[df["Condition_MED"] == "OFF"].set_index(
        ["Patient_ID", "Hand_Condition"]
    )[kinematic_vars]
    df_on = df[df["Condition_MED"] == "ON"].set_index(["Patient_ID", "Hand_Condition"])[
        kinematic_vars
    ]

    common_idx = df_off.index.intersection(df_on.index)
    df_diff = (df_on.loc[common_idx] - df_off.loc[common_idx]).dropna()
    print(
        f"  Paired ON-OFF observations available (post-99th pct filter): {len(df_diff)}"
    )

    if len(df_diff) < 10:
        print("  Insufficient paired observations for Sparse PCA.")
        return None

    scaler = StandardScaler()
    diff_scaled = scaler.fit_transform(df_diff)

    spca = SparsePCA(n_components=3, alpha=1, random_state=42)
    spca.fit(diff_scaled)

    raw_loadings = pd.DataFrame(
        spca.components_.T, index=kinematic_vars, columns=["PC1", "PC2", "PC3"]
    )
    aligned_loadings = align_sparse_pca_domains(raw_loadings)
    aligned_loadings.to_csv(
        os.path.join(output_folder, f"my_SparsePCA_Loadings_{task_label}.csv")
    )
    print(f"  Saved Sparse PCA loadings for {task_label}.")
    return aligned_loadings


def plot_lmm_barchart(lmm_df, task_label, output_folder):
    """Plot a horizontal bar chart ordered as in Fig. 1a-b of Lange et al."""
    if lmm_df is None or lmm_df.empty:
        return

    ordered_vars = [v for v in KINEMATIC_VARS if v in lmm_df["Variable"].values]
    plot_df = lmm_df.set_index("Variable").loc[ordered_vars].iloc[::-1].reset_index()
    plot_df["Label"] = plot_df["Variable"].map(DISPLAY_LABELS)

    colors = [
        "#d95f02" if val > 0 else "#7570b3" for val in plot_df["Percentage_Change"]
    ]
    alphas = [
        0.95 if sig == "Yes" else 0.35 for sig in plot_df["Significant_Bonferroni"]
    ]

    _, ax = plt.subplots(figsize=(7.5, 6.2))
    bars = ax.barh(
        plot_df["Label"],
        plot_df["Percentage_Change"],
        color=colors,
        edgecolor="black",
        height=0.72,
    )
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)

    alpha_val = lmm_df["Bonferroni_Alpha"].iloc[0]
    ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Percentage Change vs. Med OFF [%]")
    ax.set_title(
        f"{task_label.replace('_', ' ')} (Levodopa Effect)\n"
        f"(Solid = Significant after Bonferroni p < {alpha_val:.5f})"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"my_Fig1_LMM_{task_label}.png"), dpi=300)
    plt.close()


def plot_strongest_modulation_heatmap(
    lmm_a, lmm_b, name_a, name_b, group_label, output_folder
):
    """
    Replicates Fig. 1c: Heatmap of kinematic features that are statistically
    significant after Bonferroni correction AND exhibit >10% modulation in
    BOTH tasks.
    """
    if lmm_a is None or lmm_b is None:
        return

    df_a = lmm_a.set_index("Variable")
    df_b = lmm_b.set_index("Variable")
    common_vars = [v for v in KINEMATIC_VARS if v in df_a.index and v in df_b.index]

    selected_vars = []
    for v in common_vars:
        sig_a = df_a.loc[v, "Significant_Bonferroni"] == "Yes"
        sig_b = df_b.loc[v, "Significant_Bonferroni"] == "Yes"
        mod_a = abs(df_a.loc[v, "Percentage_Change"]) > 10.0
        mod_b = abs(df_b.loc[v, "Percentage_Change"]) > 10.0
        if sig_a and sig_b and mod_a and mod_b:
            selected_vars.append(v)

    if not selected_vars:
        print(
            f"No features exceeded >10% significant modulation across both "
            f"{name_a} and {name_b}."
        )
        return

    col_a = name_a.replace("_", " ")
    col_b = name_b.replace("_", " ")
    heatmap_df = pd.DataFrame(
        {
            col_a: [df_a.loc[v, "Percentage_Change"] for v in selected_vars],
            col_b: [df_b.loc[v, "Percentage_Change"] for v in selected_vars],
        },
        index=[DISPLAY_LABELS[v] for v in selected_vars],
    )

    fig_h = max(4.2, 0.55 * len(selected_vars) + 1.5)
    _, ax = plt.subplots(figsize=(6.2, fig_h))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".1f",
        cmap="coolwarm",
        center=0,
        vmin=-35,
        vmax=35,
        linewidths=0.6,
        linecolor="grey",
        cbar_kws={"label": "Percentage Change [%]"},
        ax=ax,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_xlabel("Task")
    ax.set_title(
        "Kinematic Features with the Strongest\n"
        "Modulation by Levodopa across Tasks (>10%)",
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_folder, f"my_Fig1c_Heatmap_{group_label}.png"),
        dpi=300,
    )
    plt.close()
    print(
        f"Saved heatmap my_Fig1c_Heatmap_{group_label}.png "
        f"({len(selected_vars)} features)."
    )


def plot_sparse_pca_radars(aligned_df, task_label, output_folder):
    """Generate radar plots for all available variables in the Sparse PCA domains."""
    if aligned_df is None:
        return

    radar_vars = [v for v in KINEMATIC_VARS if v in aligned_df.index]
    radar_labels = [DISPLAY_LABELS[v] for v in radar_vars]
    n_vars = len(radar_vars)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]

    _, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), subplot_kw={"polar": True})
    plt.subplots_adjust(wspace=0.50, top=0.80, bottom=0.10, left=0.05, right=0.95)

    domain_titles = [
        ("PC1_Speed", "PC1: Movement Speed"),
        ("PC2_Consistency", "PC2: Performance Consistency"),
        ("PC3_Timing_Scale", "PC3: Movement Timing & Scale"),
    ]

    for ax, (col, title) in zip(axes, domain_titles):
        vals = aligned_df.loc[radar_vars, col].values
        top4_idx = np.argsort(np.abs(vals))[-4:]
        plot_vals = vals.tolist() + [vals[0]]

        ax.set_ylim(-0.7, 0.7)
        ax.set_yticks([-0.5, 0.0, 0.5])
        ax.set_yticklabels(["-0.5", "0.0", "0.5"], fontsize=7, color="grey")
        ax.plot(angles, plot_vals, color="#1f78b4", linewidth=1.6)
        ax.fill(angles, plot_vals, color="#a6cee3", alpha=0.35)

        for idx in top4_idx:
            ax.scatter(
                angles[idx],
                vals[idx],
                color="#d95f02",
                s=45,
                zorder=5,
                edgecolor="black",
                linewidth=0.6,
            )

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([])

        for idx, (angle, label_text) in enumerate(zip(angles[:-1], radar_labels)):
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)
            if cos_a > 0.15:
                ha = "left"
            elif cos_a < -0.15:
                ha = "right"
            else:
                ha = "center"

            r_pos = 0.85 if abs(sin_a) > 0.85 else 0.79
            is_top = idx in top4_idx

            ax.text(
                angle,
                r_pos,
                label_text,
                size=7.6,
                ha=ha,
                va="center",
                fontweight="bold" if is_top else "normal",
                color="#b2182b" if is_top else "#222222",
            )

        ax.set_title(
            f"{title}\n({task_label.replace('_', ' ')})",
            fontsize=10.5,
            fontweight="bold",
            pad=28,
        )

    plt.savefig(
        os.path.join(output_folder, f"my_Fig1_Radar_{task_label}.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def compare_cross_task_loadings(loadings_a, loadings_b, name_a, name_b, output_folder):
    """
    Compare domain-aligned Sparse PCA loadings across tasks using labeled
    scatter plots and linear fits.
    """
    if loadings_a is None or loadings_b is None:
        return

    common_vars = loadings_a.index.intersection(loadings_b.index)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    plt.subplots_adjust(wspace=0.4)

    domain_specs = [
        ("PC1_Speed", "PC1 Scatter", "PC1"),
        ("PC2_Consistency", "PC2 Scatter", "PC2"),
        ("PC3_Timing_Scale", "PC3 Scatter", "PC3"),
    ]
    task_a = name_a.replace("_", " ")
    task_b = name_b.replace("_", " ")

    print(f"\n--- Cross-Task Sparse PCA Correlation: {name_a} vs {name_b} ---")
    for ax, (col, title, pc) in zip(axes, domain_specs):
        va = loadings_a.loc[common_vars, col]
        vb = loadings_b.loc[common_vars, col]
        mask = ~((va == 0) & (vb == 0))
        va_nz, vb_nz = va[mask], vb[mask]

        if len(va_nz) >= 3:
            r, p = pearsonr(va_nz, vb_nz)
            p_str = "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"
            print(f"  {title}: r = {r:.3f}, {p_str} " f"(n={len(va_nz)} non-zero vars)")

            x = va_nz.values
            y = vb_nz.values
            labels = [DISPLAY_LABELS.get(v, v) for v in va_nz.index]

            sns.regplot(
                x=x,
                y=y,
                ax=ax,
                ci=95,
                scatter_kws={
                    "color": "#3f83c5",
                    "s": 30,
                    "zorder": 5,
                    "edgecolors": "white",
                    "linewidths": 0.6,
                },
                line_kws={"color": "#172a9b", "linewidth": 1.25, "zorder": 2},
                color="#172a9b",
            )
            x_span = max(x.max() - x.min(), 0.2)
            y_span = max(y.max() - y.min(), 0.2)
            ax.set_xlim(x.min() - 0.08 * x_span, x.max() + 0.08 * x_span)
            ax.set_ylim(y.min() - 0.08 * y_span, y.max() + 0.08 * y_span)
            ax.set_box_aspect(1)

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            axes_bounds = ax.get_window_extent(renderer)
            font_properties = FontProperties(size=7)
            points = ax.transData.transform(np.column_stack((x, y)))
            placed_boxes = []
            directions = (
                (1, 1, "left"),
                (1, -1, "left"),
                (-1, 1, "right"),
                (-1, -1, "right"),
                (0, 1, "center"),
                (0, -1, "center"),
                (1, 0, "left"),
                (-1, 0, "right"),
            )

            for idx in sorted(range(len(labels)), key=lambda i: -len(labels[i])):
                width, height, _ = renderer.get_text_width_height_descent(
                    labels[idx], font_properties, ismath=False
                )
                best_position = None
                best_score = float("inf")

                for radius in (4, 7, 10, 14, 19, 25, 32):
                    offset = renderer.points_to_pixels(radius)
                    for dx, dy, alignment in directions:
                        anchor_x = points[idx, 0] + dx * offset
                        anchor_y = points[idx, 1] + dy * offset
                        left = (
                            anchor_x
                            if alignment == "left"
                            else anchor_x - width
                            if alignment == "right"
                            else anchor_x - width / 2
                        )
                        bottom = anchor_y - height / 2
                        box = (left, bottom, left + width, bottom + height)
                        padding = 2
                        collision_box = (
                            box[0] - padding,
                            box[1] - padding,
                            box[2] + padding,
                            box[3] + padding,
                        )
                        inside_axes = (
                            collision_box[0] >= axes_bounds.x0
                            and collision_box[1] >= axes_bounds.y0
                            and collision_box[2] <= axes_bounds.x1
                            and collision_box[3] <= axes_bounds.y1
                        )
                        overlaps = sum(
                            collision_box[0] < other[2]
                            and collision_box[2] > other[0]
                            and collision_box[1] < other[3]
                            and collision_box[3] > other[1]
                            for other in placed_boxes
                        )
                        score = overlaps * 100 + (0 if inside_axes else 1000) + radius
                        if score < best_score:
                            best_score = score
                            best_position = (
                                dx * radius,
                                dy * radius,
                                alignment,
                                collision_box,
                            )
                        if inside_axes and overlaps == 0:
                            best_position = (
                                dx * radius,
                                dy * radius,
                                alignment,
                                collision_box,
                            )
                            best_score = -1
                            break
                    if best_score == -1:
                        break

                dx, dy, alignment, box = best_position
                placed_boxes.append(box)
                ax.annotate(
                    labels[idx],
                    xy=(x[idx], y[idx]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7,
                    ha=alignment,
                    va="center",
                    color="#111111",
                    arrowprops={
                        "arrowstyle": "-",
                        "color": "#777777",
                        "linewidth": 0.55,
                        "shrinkA": 1,
                        "shrinkB": 2,
                    },
                    zorder=4,
                )

            ax.set_title(
                f"{title}\nr={r:.2f} ({p_str})",
                fontsize=11,
                fontweight="bold",
                pad=8,
            )
        else:
            ax.set_title(f"{title} (insufficient non-zero vars)")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel(f"{task_a} {pc}")
        ax.set_ylabel(f"{task_b} {pc}")

    fig.savefig(
        os.path.join(output_folder, f"my_CrossTask_SparsePCA_{name_a}_vs_{name_b}.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "data")
    output_dir = os.path.join(script_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    tasks = {
        "Finger_Tapping": "my_summary_ft.csv",
        "Hand_Movement": "my_summary_hm.csv",
        "Leg_Agility": "my_summary_la.csv",
        "Toe_Tapping": "my_summary_tt.csv",
    }

    lmm_results_dict = {}
    sparse_loadings_dict = {}

    for task_label, filename in tasks.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: {path} not found. Skipping.")
            continue

        lmm_df = analyze_lmm_and_standard_pca(path, task_label, output_dir)
        plot_lmm_barchart(lmm_df, task_label, output_dir)
        aligned_spca = analyze_sparse_pca_on_diff(path, task_label, output_dir)
        plot_sparse_pca_radars(aligned_spca, task_label, output_dir)

        lmm_results_dict[task_label] = lmm_df
        sparse_loadings_dict[task_label] = aligned_spca

    # Upper Limb comparisons (exact paper replication: Fig. 1c & Fig. 1j-l)
    if (
        "Finger_Tapping" in sparse_loadings_dict
        and "Hand_Movement" in sparse_loadings_dict
    ):
        plot_strongest_modulation_heatmap(
            lmm_results_dict["Finger_Tapping"],
            lmm_results_dict["Hand_Movement"],
            "Finger_Tapping",
            "Hand_Movement",
            "UpperLimbs",
            output_dir,
        )
        compare_cross_task_loadings(
            sparse_loadings_dict["Finger_Tapping"],
            sparse_loadings_dict["Hand_Movement"],
            "Finger_Tapping",
            "Hand_Movement",
            output_dir,
        )

    # Lower Limb comparisons (extension to Leg Agility vs Toe Tapping)
    if "Leg_Agility" in sparse_loadings_dict and "Toe_Tapping" in sparse_loadings_dict:
        plot_strongest_modulation_heatmap(
            lmm_results_dict["Leg_Agility"],
            lmm_results_dict["Toe_Tapping"],
            "Leg_Agility",
            "Toe_Tapping",
            "LowerLimbs",
            output_dir,
        )
        compare_cross_task_loadings(
            sparse_loadings_dict["Leg_Agility"],
            sparse_loadings_dict["Toe_Tapping"],
            "Leg_Agility",
            "Toe_Tapping",
            output_dir,
        )

    print(
        "\nAll domain-aligned analyses, heatmaps, radar plots, and "
        "cross-task plots saved to 'output/'."
    )
