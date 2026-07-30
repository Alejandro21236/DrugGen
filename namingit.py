#!/usr/bin/env python3
import pandas as pd
from pathlib import Path

# Paths to the files
checken_path = Path("/fs/scratch/PAS2942/Alejandro/druggen/checken.csv")
therapy_path = Path("/fs/scratch/PAS2942/Alejandro/druggen/BRCA_manifest_folds/therapy_events.tsv")

def normalize(x):
    return str(x).strip()

# Load checken.csv
checken = pd.read_csv(checken_path)
if 'normalized_name' not in checken.columns:
    raise ValueError("checken.csv must have 'normalized_name' column")
checken_names = set(checken['normalized_name'].map(normalize))
print(f"Unique drug names in checken.csv ({len(checken_names)}):")
for name in sorted(checken_names):
    print(name)

# Load therapy_events.tsv
therapy = pd.read_csv(therapy_path, sep="\t", low_memory=False)
drug_cols = [c for c in ["normalized_name","raw_agent","agent","drug_name","therapy_name"] if c in therapy.columns]

therapy_names = set()
for col in drug_cols:
    therapy_names.update(therapy[col].dropna().map(normalize).unique())

print(f"\nUnique drug names in therapy_events.tsv ({len(therapy_names)}):")
for name in sorted(therapy_names):
    print(name)
