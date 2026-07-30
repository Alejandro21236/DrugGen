import pandas as pd
from pathlib import Path

# Paths
target_map_path = Path("/fs/scratch/PAS2942/Alejandro/druggen/checken.csv")
manifest_dir = Path("/fs/scratch/PAS2942/Alejandro/druggen/BRCA_manifest_folds")

# Load target map
targets = pd.read_csv(target_map_path, sep=",")
targets['normalized_name'] = targets['normalized_name'].astype(str).str.strip()
target_names = set(targets['normalized_name'])

# Loop through all therapy_events.tsv in the manifest dir
therapy_files = list(manifest_dir.glob("therapy_events.tsv"))
if not therapy_files:
    print("[WARN] No therapy_events.tsv found in manifest dir")
else:
    for file in therapy_files:
        print(f"\nChecking file: {file}")
        df = pd.read_csv(file, sep="\t", low_memory=False)
        # Find all potential drug columns
        drug_cols = [c for c in ["normalized_name","raw_agent","agent","drug_name","therapy_name"] if c in df.columns]
        if not drug_cols:
            print("  No drug columns found in this file.")
            continue

        # Collect all unique drug names from these columns
        manifest_drugs = set()
        for col in drug_cols:
            manifest_drugs.update(df[col].dropna().astype(str).str.strip().unique())

        # Compare to target map
        missing = manifest_drugs - target_names
        matched = manifest_drugs & target_names
        print(f"  Total drugs in manifest: {len(manifest_drugs)}")
        print(f"  Matched in checken.csv: {len(matched)}")
        print(f"  Missing from checken.csv: {len(missing)}")
        if missing:
            print("  Missing drugs (sample 20):", list(missing)[:20])
