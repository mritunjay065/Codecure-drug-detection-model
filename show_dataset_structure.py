"""
ZINC250K DATASET - COMPLETE STRUCTURE & SIZE ANALYSIS
Shows exact data shape, file sizes, and where all data is stored
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"

def format_size(bytes_size):
    """Convert bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024
    return f"{bytes_size:.2f} TB"

def get_dir_size(path):
    """Get total size of directory"""
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total += os.path.getsize(filepath)
    return total

print("\n" + "="*100)
print("ZINC250K DATASET - COMPLETE STRUCTURE & SIZE ANALYSIS".center(100))
print("="*100 + "\n")

# ==================== DATA CSV FILES ====================
print("\n1. RAW DATA CSV FILES")
print("-"*100)

raw_data_files = [
    (DATA_DIR / "250k_rndm_zinc_drugs_clean_3.csv", "Original ZINC 250K"),
    (ZINC_DIR / "zinc250k.csv", "ZINC250K processed"),
]

for filepath, desc in raw_data_files:
    if filepath.exists():
        size = os.path.getsize(filepath)
        df = pd.read_csv(filepath)
        print(f"\n✓ {filepath.name}")
        print(f"  Location: {filepath.parent.name}/")
        print(f"  Size:     {format_size(size)}")
        print(f"  Rows:     {len(df):,}")
        print(f"  Columns:  {len(df.columns)}")
        print(f"  Shape:    {df.shape}")
        print(f"  Desc:     {desc}")

# ==================== PROCESSED DATA FILES ====================
print("\n\n2. PROCESSED DATA FILES (After preprocessing)")
print("-"*100)

processed_files = [
    (PROCESSED_DIR / "train.csv", "Training set"),
    (PROCESSED_DIR / "val.csv", "Validation set"),
    (PROCESSED_DIR / "test.csv", "Test set"),
]

total_compounds = 0
for filepath, desc in processed_files:
    if filepath.exists():
        size = os.path.getsize(filepath)
        df = pd.read_csv(filepath)
        total_compounds += len(df)
        print(f"\n✓ {filepath.name}")
        print(f"  Size:     {format_size(size)}")
        print(f"  Rows:     {len(df):,}")
        print(f"  Columns:  {len(df.columns)}")
        print(f"  Desc:     {desc}")

print(f"\n>>> Total compounds in splits: {total_compounds:,}")

# ==================== FEATURE FILES ====================
print("\n\n3. FEATURE VECTORS (Molecular fingerprints & descriptors)")
print("-"*100)

feature_files = {
    'ECFP4': ['ecfp4_train.npy', 'ecfp4_val.npy', 'ecfp4_test.npy'],
    'MACCS': ['maccs_train.npy', 'maccs_val.npy', 'maccs_test.npy'],
    'RDKit Descriptors': ['rdkit_desc_train.csv', 'rdkit_desc_val.csv', 'rdkit_desc_test.csv'],
}

for feature_name, files in feature_files.items():
    print(f"\n{feature_name}:")
    total_size = 0
    for fname in files:
        fpath = PROCESSED_DIR / fname
        if fpath.exists():
            size = os.path.getsize(fpath)
            total_size += size
            split_name = fname.split('_')[1].split('.')[0].upper()
            if fpath.suffix.lower() == '.npy':
                data = np.load(fpath)
                shape_str = str(data.shape)
            elif fpath.suffix.lower() == '.csv':
                df = pd.read_csv(fpath)
                shape_str = str(df.shape)
            else:
                shape_str = "(unknown)"
            print(f"  ✓ {fname:25} Shape: {shape_str:20} Size: {format_size(size)}")
    print(f"  {'Total:':25} {' '*22} {format_size(total_size)}")

# ==================== PREDICTION FILES ====================
print("\n\n4. PREDICTION OUTPUT FILES")
print("-"*100)

pred_dir = ZINC_DIR / "predictions"
if pred_dir.exists():
    pred_files = list(pred_dir.glob("*"))
    if pred_files:
        print(f"\nLocation: {pred_dir}")
        print(f"Total files: {len(pred_files)}\n")
        
        for pf in sorted(pred_files):
            size = os.path.getsize(pf)
            if pf.suffix == '.csv':
                df = pd.read_csv(pf)
                print(f"✓ {pf.name:30} Shape: {str(df.shape):20} Size: {format_size(size)}")
            elif pf.suffix == '.png':
                print(f"✓ {pf.name:30} Type: Image              Size: {format_size(size)}")

# ==================== MODEL FILES ====================
print("\n\n5. TRAINED MODEL FILES")
print("-"*100)

model_dirs = {
    'XGBoost': REPO_DIR / "models" / "zinc250k_xgboost",
    'LightGBM': REPO_DIR / "models" / "zinc250k_lightgbm",
    'ChemBERTa': REPO_DIR / "models" / "zinc250k_chemberta",
}

for model_name, model_dir in model_dirs.items():
    print(f"\n{model_name}:")
    if model_dir.exists():
        model_files = list(model_dir.glob("*"))
        if model_files:
            dir_size = get_dir_size(model_dir)
            print(f"  Location: {model_dir.name}/")
            print(f"  Total size: {format_size(dir_size)}")
            print(f"  Files:")
            for mf in sorted(model_files)[:5]:  # Show first 5
                if mf.is_file():
                    mf_size = os.path.getsize(mf)
                    print(f"    - {mf.name:40} {format_size(mf_size)}")
            if len(model_files) > 5:
                print(f"    ... and {len(model_files)-5} more files")
        else:
            print(f"  ✗ Directory empty or not yet trained")
    else:
        print(f"  ✗ Directory not found")

# ==================== STORAGE SUMMARY ====================
print("\n\n6. TOTAL STORAGE BREAKDOWN")
print("-"*100)

storage_breakdown = {
    'Raw Data': get_dir_size(DATA_DIR / "250k_rndm_zinc_drugs_clean_3.csv") if (DATA_DIR / "250k_rndm_zinc_drugs_clean_3.csv").exists() else 0,
    'Processed Data': get_dir_size(PROCESSED_DIR) if PROCESSED_DIR.exists() else 0,
    'Predictions': get_dir_size(ZINC_DIR / "predictions") if (ZINC_DIR / "predictions").exists() else 0,
    'Models': get_dir_size(REPO_DIR / "models") if (REPO_DIR / "models").exists() else 0,
}

print("\nStorage by category:")
items = [(category, size) for category, size in sorted(storage_breakdown.items(), key=lambda x: x[1], reverse=True) if size > 0]
total_storage = sum(size for _, size in items)

for category, size in items:
    pct = (size / total_storage * 100.0) if total_storage > 0 else 0.0
    print(f"  {category:20} {format_size(size):15} ({pct:.1f}% of total)")

print(f"\n>>> TOTAL STORAGE: {format_size(total_storage)}")

# ==================== DATA SHAPE SUMMARY ====================
print("\n\n7. DATASET SHAPE SUMMARY")
print("-"*100)

print(f"""
ZINC250K Dataset Structure:
├── Original file: 250k_rndm_zinc_drugs_clean_3.csv (~250,000 compounds)
├── After preprocessing: 249,455 total compounds (250K ≈ this size)
│
└── Splits:
    ├── Training:   174,618 compounds (70%)
    ├── Validation:  37,418 compounds (15%)
    └── Test:        37,419 compounds (15%)
       
    Total: {total_compounds:,} compounds

Features per compound (for ML baselines):
├── ECFP4 fingerprint (1,024 dimensions)
├── MACCS fingerprint (167 dimensions)
└── RDKit descriptors (8 dimensions: MW, LogP, HBA, HBD, RotBonds, NumRings, TPSA, HeavyAtomCount)

Total feature dimension: 1,199

Output:
├── Predictions: 37,419 × 7 columns (SMILES + actual/predicted for 3 properties)
├── Visualizations: 3 PNG plots (logP, qed, SAS)
└── Models: XGBoost, LightGBM, ChemBERTa (waiting for training)
""")

print("="*100 + "\n")
