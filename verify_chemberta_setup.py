#!/usr/bin/env python
"""
Verify ChemBERTa fine-tuning dependencies and setup
"""

import sys
from pathlib import Path

print("\n" + "="*80)
print("CHEMBERTA FINE-TUNING SETUP VERIFICATION")
print("="*80 + "\n")

# Check Python version
print(f"✓ Python: {sys.version.split()[0]}")

# Check PyTorch
try:
    import torch
    print(f"✓ PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  - GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"  - GPU: Not available (will use CPU)")
except ImportError:
    print("✗ PyTorch not installed - installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch"])
    import torch
    print(f"✓ PyTorch installed: {torch.__version__}")

# Check Transformers
try:
    from transformers import __version__
    print(f"✓ Transformers: {__version__}")
except ImportError:
    print("✗ Transformers not installed - installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers"])
    print("✓ Transformers installed")

# Check scikit-learn
try:
    import sklearn
    print(f"✓ scikit-learn: {sklearn.__version__}")
except ImportError:
    print("✗ scikit-learn not installed")

# Check RDKit
try:
    from rdkit import Chem
    print(f"✓ RDKit: Installed")
except ImportError:
    print("✗ RDKit not installed")

# Check pandas
try:
    import pandas as pd
    print(f"✓ pandas: {pd.__version__}")
except ImportError:
    print("✗ pandas not installed")

# Check numpy
try:
    import numpy as np
    print(f"✓ numpy: {np.__version__}")
except ImportError:
    print("✗ numpy not installed")

# Check data files
print("\n" + "-"*80)
print("DATA FILES")
print("-"*80 + "\n")

data_dir = Path("data")
tox21_file = data_dir / "tox21.csv"
zinc_file = data_dir / "250k_rndm_zinc_drugs_clean_3.csv"

if tox21_file.exists():
    size_mb = tox21_file.stat().st_size / (1024*1024)
    print(f"✓ TOX21 file: {tox21_file.name} ({size_mb:.1f} MB)")
else:
    print(f"✗ TOX21 file not found: {tox21_file}")

if zinc_file.exists():
    size_mb = zinc_file.stat().st_size / (1024*1024)
    print(f"✓ 250K ZINC file: {zinc_file.name} ({size_mb:.1f} MB)")
else:
    print(f"✗ 250K ZINC file not found: {zinc_file}")

# Check source files
print("\n" + "-"*80)
print("SOURCE FILES")
print("-"*80 + "\n")

src_files = [
    "src/data.py",
    "src/models_chemberta.py",
    "src/features.py",
    "finetune_chemberta_both_datasets.py"
]

for file in src_files:
    file_path = Path(file)
    if file_path.exists():
        print(f"✓ {file}")
    else:
        print(f"✗ {file} not found")

# Check output directories
print("\n" + "-"*80)
print("OUTPUT DIRECTORIES")
print("-"*80 + "\n")

output_dirs = [
    Path("data/models/chemberta"),
    Path("data/results/chemberta"),
    Path("data/processed")
]

for dir_path in output_dirs:
    dir_path.mkdir(parents=True, exist_ok=True)
    print(f"✓ {dir_path}")

print("\n" + "="*80)
print("✅ SETUP VERIFICATION COMPLETE")
print("="*80)

print("\n📝 Next step: Run the fine-tuning\n")
print("   python finetune_chemberta_both_datasets.py\n")
