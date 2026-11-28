import os
import re
from pathlib import Path

import pandas as pd


def parse_filename(filename: str):
    """Extract patient ID, medication state, task name, and body side from filename."""
    pattern = re.compile(
        r"(SEL_DBS_\d+)\s*(ON|OFF)_([a-zA-Z\s]+)\s*(Left|Right)", re.IGNORECASE
    )
    match = pattern.search(filename)
    if match:
        return (
            match.group(1).upper(),
            match.group(2).capitalize(),
            match.group(3).strip().title(),
            match.group(4).title(),
        )
    return None, None, None, None


def build_repo_compatible_datasets(
    base_dir: str = "raw_data/raccolta csv",
    clinical_csv: str = "raw_data/Clinical_scales_v3_06_2025.csv",
    output_dir: str = "data",
):
    """Build long-format kinematic CSVs merged with patient age from clinical scales."""
    if not Path(clinical_csv).exists():
        print(f"Error: Clinical file '{clinical_csv}' does not exist.")
        return

    # Read clinical CSV safely handling BOM and delimiter
    clin = pd.read_csv(clinical_csv, sep=None, engine="python", encoding="utf-8-sig")
    clin.columns = [c.strip() for c in clin.columns]

    id_col = next(
        (c for c in clin.columns if c.upper() in ["ID", "PATIENT ID", "PATIENT_ID"]),
        None,
    )
    age_col = next((c for c in clin.columns if "AGE" in c.upper()), None)

    if not id_col or not age_col:
        print(
            f"Error: Could not find ID or Age columns in clinical file. Found: {list(clin.columns)}"
        )
        return

    clin["Patient_ID"] = (
        clin[id_col]
        .astype(str)
        .str.strip()
        .str.replace(" ", "_", regex=False)
        .str.upper()
    )
    clin[age_col] = pd.to_numeric(
        clin[age_col].astype(str).str.replace(",", "."), errors="coerce"
    )
    age_map = clin.set_index("Patient_ID")[age_col].to_dict()

    # Map VisionMD exported feature names to the exact column names expected by Run Analysis.py
    feature_rename_map = {
        "meanamplitude": "meanamplitude",
        "stdamplitude": "stdamplitude",
        "meanrmsvelocity": "meanrmsvelocity",
        "stdrmsvelocity": "stdrmsvelocity",
        "meanopeningspeed": "meanopeningspeed",
        "stdopeningspeed": "stdopeningspeed",
        "meanclosingspeed": "meanclosingspeed",
        "stdclosingspeed": "stdclosingspeed",
        "meancycleduration": "meancycleduration",
        "stdcycleduration": "stdcycleduration",
        "rangecycleduration": "rangecycleduration",
        "amplitudedecay": "amplitudedecay",
        "velocitydecay": "velocitydecay",
        "frequencydecay": "ratedecay",
        "ratedecay": "ratedecay",
        "cvamplitude": "cvamplitude",
        "cvcycleduration": "cvcycleduration",
        "frequency": "rate",
        "rate": "rate",
        "meanspeed": "meanspeed",
        "stdspeed": "stdspeed",
        "cvspeed": "cvspeed",
        "cvrmsvelocity": "cvrmsvelocity",
        "cvopeningspeed": "cvopeningspeed",
        "cvclosingspeed": "cvclosingspeed",
    }

    task_mapping = {
        "hand": "my_summary_hm.csv",
        "finger": "my_summary_ft.csv",
        "leg": "my_summary_la.csv",
        "toe": "my_summary_tt.csv",
    }

    records_by_task = {v: [] for v in task_mapping.values()}
    base_path = Path(base_dir)

    if not base_path.exists():
        print(f"Error: Base directory '{base_dir}' does not exist.")
        return

    for root, _, files in os.walk(base_path):
        if "annotation" in root.lower():
            continue
        for file in files:
            if not file.lower().endswith(".csv"):
                continue
            patient_id, state, task, side = parse_filename(file)
            if not task:
                continue

            out_filename = next(
                (v for k, v in task_mapping.items() if k in task.lower()), None
            )
            if not out_filename:
                continue

            df_file = pd.read_csv(
                Path(root) / file, sep=None, engine="python", encoding="utf-8-sig"
            )
            if df_file.shape[1] < 2:
                continue

            row_dict = {
                "Patient ID": patient_id,
                "Condition MED": state,
                "Hand Condition": side,
                "Age_at_Visit": age_map.get(patient_id, pd.NA),
            }

            for _, r in df_file.iterrows():
                raw_feat = str(r.iloc[0]).strip().lower().replace(" ", "")
                val = pd.to_numeric(str(r.iloc[1]).replace(",", "."), errors="coerce")
                mapped_feat = feature_rename_map.get(raw_feat, raw_feat)
                row_dict[mapped_feat] = val

            records_by_task[out_filename].append(row_dict)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for out_filename, rows in records_by_task.items():
        if not rows:
            print(f"Warning: No records found for {out_filename}")
            continue
        df_out = pd.DataFrame(rows)
        df_out = df_out.groupby(
            ["Patient ID", "Condition MED", "Hand Condition"], as_index=False
        ).first()
        df_out.to_csv(out_path / out_filename, sep=";", index=False)
        print(
            f"Saved {out_filename}: {df_out.shape[0]} rows, {df_out['Patient ID'].nunique()} unique patients"
        )


if __name__ == "__main__":
    build_repo_compatible_datasets()
