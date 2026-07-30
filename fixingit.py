import pandas as pd
from pathlib import Path

checken_path = Path("/fs/scratch/PAS2942/Alejandro/druggen/checken.csv")

# Load
df = pd.read_csv(checken_path)

# Replace underscores with spaces in the drug names
df['normalized_name'] = df['normalized_name'].astype(str).str.replace("_", " ")

# Save back, overwrite
df.to_csv(checken_path, index=False)

print(f"[OK] Fixed checken.csv: replaced underscores with spaces.")
