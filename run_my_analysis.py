"""
Replicates the VisionSC_med LMM and PCA pipeline (Run Analysis.py) as well as the
Sparse PCA on standardized ON-OFF differences and cross-task loading correlations
described in Lange et al. (npj Parkinson's Disease, 2025) across all 4 motor tasks.
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA, SparsePCA
from sklearn.preprocessing import StandardScaler
from statsmodels.formula.api import mixedlm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


KINEMATIC_VARS = [
    "meanamplitude",
    "stdamplitude",
    "meanrmsvelocity",
    "stdrmsvelocity",
    "meanopeningspeed",
    "stdopeningspeed",
    "meanclosingspeed",
    "stdclosingspeed",
    "meancycleduration",
    "stdcycleduration",
    "rangecycleduration",
    "amplitudedecay",
    "velocitydecay",
    "ratedecay",
    "cvamplitude",
    "cvcycleduration",
    "rate",
    "meanspeed",
    "stdspeed",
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


def fit_mixedlm(formula, data, groups, max_retries=3):
    """Fits a MixedLM model with retries using different optimizers."""
    optimizers = ["lbfgs", "cg", "bfgs"]
    for attempt in range(min(max_retries, len(optimizers))):
        try:
            model = mixedlm(formula, data, groups=groups)
            return model.fit(method=optimizers[attempt])
        except (np.linalg.LinAlgError, ValueError, RuntimeError):
            if attempt == max_retries - 1:
                return None
    return None


def analyze_lmm_and_standard_pca(input_file_path, task_label, output_folder):
    """Runs individual variable LMMs and standard PCA LMMs (matching Run Analysis.py)."""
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
            [df_pca[["Patient_ID", condition_var, "Age_at_Visit"]], df_pca_scores],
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
            os.path.join(output_folder, f"my_LMM_Results_{task_label}.csv"), index=False
        )
        print(
            f"  Saved LMM results ({len(res_df)} variables, Bonferroni alpha={alpha_indiv:.5f})."
        )
        return res_df
    return None


def analyze_sparse_pca_on_diff(input_file_path, task_label, output_folder):
    """
    Replicates the paper's Sparse PCA (alpha=1) on standardized ON - OFF differences
    paired by (Patient_ID, Hand_Condition).
    """
    print(f"=== [2/2] Sparse PCA (ON - OFF Diff): {task_label} ===")
    df = pd.read_csv(input_file_path, delimiter=";", decimal=".")
    df.columns = [col.replace(" ", "_") for col in df.columns]
    df["Condition_MED"] = df["Condition_MED"].astype(str).str.upper().str.strip()

    kinematic_vars = [v for v in KINEMATIC_VARS if v in df.columns]
    for v in kinematic_vars:
        df[v] = pd.to_numeric(df[v], errors="coerce")

    df_off = df[df["Condition_MED"] == "OFF"].set_index(
        ["Patient_ID", "Hand_Condition"]
    )[kinematic_vars]
    df_on = df[df["Condition_MED"] == "ON"].set_index(["Patient_ID", "Hand_Condition"])[
        kinematic_vars
    ]

    common_idx = df_off.index.intersection(df_on.index)
    df_diff = (df_on.loc[common_idx] - df_off.loc[common_idx]).dropna()
    print(f"  Paired ON-OFF observations available: {len(df_diff)}")

    if len(df_diff) < 10:
        print("  Insufficient paired observations for Sparse PCA.")
        return None

    scaler = StandardScaler()
    diff_scaled = scaler.fit_transform(df_diff)

    spca = SparsePCA(n_components=3, alpha=1, random_state=42)
    spca.fit(diff_scaled)

    loadings = pd.DataFrame(
        spca.components_.T, index=kinematic_vars, columns=["PC1", "PC2", "PC3"]
    )
    loadings.to_csv(
        os.path.join(output_folder, f"my_SparsePCA_Loadings_{task_label}.csv")
    )
    return loadings


def plot_lmm_barchart(lmm_df, task_label, output_folder):
    """Generates a horizontal bar chart of LMM % changes (similar to Fig. 1a-b)."""
    if lmm_df is None or lmm_df.empty:
        return
    plot_df = lmm_df.iloc[::-1].copy()
    colors = [
        "#d95f02" if val > 0 else "#7570b3" for val in plot_df["Percentage_Change"]
    ]
    alphas = [
        0.9 if sig == "Yes" else 0.35 for sig in plot_df["Significant_Bonferroni"]
    ]

    _, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(
        plot_df["Variable"],
        plot_df["Percentage_Change"],
        color=colors,
        edgecolor="black",
    )
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Percentage Change (Med ON vs. Med OFF) [%]")
    ax.set_title(
        f"{task_label.replace('_', ' ')} - Levodopa Effect (LMM)\n(Solid = Significant after Bonferroni)"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"my_Fig1_LMM_{task_label}.png"), dpi=300)
    plt.close()


def compare_cross_task_loadings(loadings_a, loadings_b, name_a, name_b, output_folder):
    """Computes Pearson correlations between corresponding Sparse PCA PCs across two tasks (Fig. 1j-l)."""
    if loadings_a is None or loadings_b is None:
        return

    common_vars = loadings_a.index.intersection(loadings_b.index)
    _, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    print(f"\n--- Cross-Task Sparse PCA Correlation: {name_a} vs {name_b} ---")
    for i, pc in enumerate(["PC1", "PC2", "PC3"]):
        va = loadings_a.loc[common_vars, pc]
        vb = loadings_b.loc[common_vars, pc]
        # Exclude variables that are zero in both tasks, as in paper Methods
        mask = ~((va == 0) & (vb == 0))
        va_nz, vb_nz = va[mask], vb[mask]

        if len(va_nz) >= 3:
            r, p = pearsonr(va_nz, vb_nz)
            print(f"  {pc}: r = {r:.3f}, p = {p:.5f} (n={len(va_nz)} non-zero vars)")
            axes[i].scatter(va_nz, vb_nz, color="#1f78b4", alpha=0.8)
            for var_name in va_nz.index:
                axes[i].annotate(
                    var_name, (va_nz[var_name], vb_nz[var_name]), fontsize=7, alpha=0.75
                )
            axes[i].set_title(f"{pc} Scatter\nr = {r:.2f} (p = {p:.4f})")
        else:
            axes[i].set_title(f"{pc} Scatter (insufficient non-zero vars)")

        axes[i].axhline(0, color="grey", linestyle="--", linewidth=0.6)
        axes[i].axvline(0, color="grey", linestyle="--", linewidth=0.6)
        axes[i].set_xlabel(f"{name_a} {pc}")
        axes[i].set_ylabel(f"{name_b} {pc}")

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_folder, f"my_CrossTask_SparsePCA_{name_a}_vs_{name_b}.png"),
        dpi=300,
    )
    plt.close()


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "data")
    output_dir = os.path.join(script_dir, "output", "my_results")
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

        lmm_df = analyze_lmm_and_standard_pca(path, task_label, output_dir)
        plot_lmm_barchart(lmm_df, task_label, output_dir)
        sparse_loadings_dict[task_label] = analyze_sparse_pca_on_diff(
            path, task_label, output_dir
        )

    # Compare Upper Limb tasks (exact paper replication: Fig. 1j-l)
    if (
        "Finger_Tapping" in sparse_loadings_dict
        and "Hand_Movement" in sparse_loadings_dict
    ):
        compare_cross_task_loadings(
            sparse_loadings_dict["Finger_Tapping"],
            sparse_loadings_dict["Hand_Movement"],
            "Finger_Tapping",
            "Hand_Movement",
            output_dir,
        )

    # Compare Lower Limb tasks (extension to Leg Agility vs Toe Tapping)
    if "Leg_Agility" in sparse_loadings_dict and "Toe_Tapping" in sparse_loadings_dict:
        compare_cross_task_loadings(
            sparse_loadings_dict["Leg_Agility"],
            sparse_loadings_dict["Toe_Tapping"],
            "Leg_Agility",
            "Toe_Tapping",
            output_dir,
        )

    print("\nAll analyses and plots saved to 'output/my_results/'.")
