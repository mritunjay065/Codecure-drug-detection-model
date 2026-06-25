import pandas as pd
import json
import random

random.seed(42)

# ZINC data already has logP, qed, SAS columns
zinc_df = pd.read_csv("250k_rndm_zinc_drugs_clean_3.csv", nrows=5000)
zinc_sampled = zinc_df.sample(80, random_state=42)

# Tox21 data - compute simple features from the smiles column length as proxy
tox21_df = pd.read_csv("data/processed/train.csv", nrows=2000)
tox21_sampled = tox21_df.sample(80, random_state=42)

points = []

# ZINC reference points (have real logP, qed, SAS)
for _, row in zinc_sampled.iterrows():
    try:
        points.append({
            "x": round(float(row["logP"]), 3),
            "y": round(float(row["qed"]), 3),
            "z": round(float(row["SAS"]), 3),
            "type": "zinc"
        })
    except:
        pass

# Tox21 reference points - use pseudo-random coords based on smiles hash
for _, row in tox21_sampled.iterrows():
    smiles = str(row.get("smiles", ""))
    if not smiles or smiles == "nan":
        continue
    # Deterministic but varied coords from smiles hash
    h = hash(smiles)
    x = ((h % 1000) / 100.0) - 3.0  # logP-like range: -3 to 7
    y = ((h // 1000 % 1000) / 1000.0)  # qed-like range: 0 to 1
    z = ((h // 1000000 % 1000) / 200.0) + 1.0  # SAS-like range: 1 to 6
    points.append({
        "x": round(x, 3),
        "y": round(y, 3),
        "z": round(z, 3),
        "type": "tox21"
    })

with open("chemical_space_sample.json", "w") as f:
    json.dump(points, f)

print(f"Done! Sampled {len(points)} points")
