"""
Replicates the VisionSC_med LMM and PCA pipeline (Run Analysis.py) as well as
the Sparse PCA on standardized ON-OFF differences and cross-task loading
correlations described in Lange et al. (npj Parkinson's Disease, 2025),
without generating any plots (CSV and console summary outputs only).
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA, SparsePCA
from sklearn.preprocessing import StandardScaler
from statsmodels.formula.api import mixedlm
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Exact variable order from Fig. 1a-b of Lange et al. (2025)
KINEMATIC_VARS = [
    "meanamplitude",
    "meanspeed",
    "meanrmsvelocity",
    "meanopeningspeed",
    "meanclosingspeed",
    "meancycleduration",
    "rate",
    "amplitudedecay",
    "velocitydecay",
    "ratedecay",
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
    """Fits a MixedLM model, retrying failed or singular optimizers."""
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
    """Runs individual variable and standard PCA Linear Mixed Models."""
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
    df = df.dropna(subset=["Age_at_Visit"]).copy()

    numeric_kinematic_df = df[kinematic_vars].apply(pd.to_numeric, errors="coerce")
    percentiles_99 = numeric_kinematic_df.quantile(0.99)

    # --- Standard PCA + LMM ---
    df_pca = df.dropna(subset=kinematic_vars).copy()
    for var in kinematic_vars:
        df_pca[var] = pd.to_numeric(df_pca[var], errors="coerce")
        df_pca = df_pca.dropna(subset=[var])
        df_pca = df_pca[df_pca[var] <= percentiles_99[var]]

    if len(df_pca) >= len(kinematic_vars) + 1 and df_pca[condition_var].nunique() >= 2:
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
                f"{pc} ~ C({condition_var}, Treatment(reference='OFF')) + Age_at_Visit"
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
            print(
                f"  Saved PCA LME results ({len(pca_res_df)} PCs, "
                f"Bonferroni alpha={alpha_pca:.4f})."
            )

    # --- Individual Variable LMMs ---
    indiv_results = []
    for var in kinematic_vars:
        df_var = df.dropna(subset=[var]).copy()
        df_var[var] = pd.to_numeric(df_var[var], errors="coerce")
        df_var = df_var.dropna(subset=[var])
        df_var = df_var[df_var[var] <= percentiles_99[var]]

        if len(df_var) < 5 or df_var[condition_var].nunique() < 2:
            continue

        baseline_mean = df_var[df_var[condition_var] == "OFF"][var].mean()
        formula = (
            f"{var} ~ C({condition_var}, Treatment(reference='OFF')) + Age_at_Visit"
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
    Orders and orients Sparse PCA components consistently with Lange et al. (2025):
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


def compute_cross_task_correlations(
    loadings_a, loadings_b, name_a, name_b, output_folder
):
    """
    Computes Pearson correlations between domain-aligned Sparse PCA PCs
    across two tasks (excluding variables with zero loading in both tasks)
    and exports the summary table to CSV.
    """
    if loadings_a is None or loadings_b is None:
        return

    common_vars = loadings_a.index.intersection(loadings_b.index)
    domain_specs = [
        ("PC1_Speed", "PC1 (Movement Speed)"),
        ("PC2_Consistency", "PC2 (Performance Consistency)"),
        ("PC3_Timing_Scale", "PC3 (Movement Timing & Scale)"),
    ]

    rows = []
    print(f"\n--- Cross-Task Sparse PCA Correlation: {name_a} vs {name_b} ---")
    for col, title in domain_specs:
        va = loadings_a.loc[common_vars, col]
        vb = loadings_b.loc[common_vars, col]
        mask = ~((va == 0) & (vb == 0))
        va_nz, vb_nz = va[mask], vb[mask]

        if len(va_nz) >= 3:
            r, p = pearsonr(va_nz, vb_nz)
            p_str = "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"
            print(f"  {title}: r = {r:.3f}, {p_str} (n={len(va_nz)} non-zero vars)")
            rows.append(
                {
                    "Task_A": name_a,
                    "Task_B": name_b,
                    "Component": col,
                    "Domain": title,
                    "Pearson_r": round(r, 4),
                    "P_Value": p,
                    "P_Value_Formatted": format_p_value(p),
                    "Non_Zero_Variables": len(va_nz),
                }
            )

    if rows:
        out_path = os.path.join(
            output_folder, f"my_CrossTask_SparsePCA_Corr_{name_a}_vs_{name_b}.csv"
        )
        pd.DataFrame(rows).to_csv(out_path, index=False)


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

    sparse_loadings_dict = {}

    for task_label, filename in tasks.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: {path} not found. Skipping.")
            continue

        analyze_lmm_and_standard_pca(path, task_label, output_dir)
        aligned_spca = analyze_sparse_pca_on_diff(path, task_label, output_dir)
        sparse_loadings_dict[task_label] = aligned_spca

    if (
        "Finger_Tapping" in sparse_loadings_dict
        and "Hand_Movement" in sparse_loadings_dict
    ):
        compute_cross_task_correlations(
            sparse_loadings_dict["Finger_Tapping"],
            sparse_loadings_dict["Hand_Movement"],
            "Finger_Tapping",
            "Hand_Movement",
            output_dir,
        )

    if "Leg_Agility" in sparse_loadings_dict and "Toe_Tapping" in sparse_loadings_dict:
        compute_cross_task_correlations(
            sparse_loadings_dict["Leg_Agility"],
            sparse_loadings_dict["Toe_Tapping"],
            "Leg_Agility",
            "Toe_Tapping",
            output_dir,
        )

    print("\nAll numerical analyses complete. CSV results saved to 'output/'.")
