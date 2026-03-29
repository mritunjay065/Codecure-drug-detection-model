"""
Step 2: ZINC250K Feature Engineering
Extract ECFP4, MACCS, RDKit descriptors for ZINC250K dataset (completely separate from Tox21)
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen
import warnings

# Suppress RDKit deprecation warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*MorganGenerator.*')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
ZINC_DIR = DATA_DIR / "zinc250k"
PROCESSED_DIR = ZINC_DIR / "processed"

def extract_ecfp4(smiles_list, batch_size=10000):
    """Extract ECFP4 fingerprints in batches using modern API"""
    logger.info("Extracting ECFP4 fingerprints...")
    ecfp4_fps = []

    # Use the modern generator API (avoids RDKit deprecation spam).
    try:
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    except Exception:
        try:
            gen = AllChem.GetMorganGenerator(radius=2, fpSize=1024)
        except TypeError:
            gen = AllChem.GetMorganGenerator(radius=2, nBits=1024)
    
    for batch_start in range(0, len(smiles_list), batch_size):
        batch_end = min(batch_start + batch_size, len(smiles_list))
        logger.info(f"  Processing batch {batch_start}-{batch_end}/{len(smiles_list)}")
        
        for i in range(batch_start, batch_end):
            smiles = smiles_list[i]
            try:
                mol = Chem.MolFromSmiles(smiles.strip())
                if mol is not None:
                    fp = gen.GetFingerprint(mol)
                    ecfp4_fps.append(np.array(fp, dtype=np.uint8))
                else:
                    ecfp4_fps.append(np.zeros(1024, dtype=np.uint8))
            except:
                ecfp4_fps.append(np.zeros(1024, dtype=np.uint8))
    
    logger.info(f"✓ ECFP4 extraction complete ({len(ecfp4_fps)} fingerprints)")
    return np.array(ecfp4_fps, dtype=np.uint8)

def extract_maccs(smiles_list, batch_size=10000):
    """Extract MACCS keys in batches"""
    logger.info("Extracting MACCS keys...")
    maccs_fps = []
    
    for batch_start in range(0, len(smiles_list), batch_size):
        batch_end = min(batch_start + batch_size, len(smiles_list))
        logger.info(f"  Processing batch {batch_start}-{batch_end}/{len(smiles_list)}")
        
        for i in range(batch_start, batch_end):
            smiles = smiles_list[i]
            try:
                mol = Chem.MolFromSmiles(smiles.strip())
                if mol is not None:
                    fp = Chem.MACCSkeys.GenMACCSKeys(mol)
                    maccs_fps.append(np.array(fp, dtype=np.uint8))
                else:
                    maccs_fps.append(np.zeros(167, dtype=np.uint8))
            except:
                maccs_fps.append(np.zeros(167, dtype=np.uint8))
    
    logger.info(f"✓ MACCS extraction complete ({len(maccs_fps)} keys)")
    return np.array(maccs_fps, dtype=np.uint8)

def extract_rdkit_descriptors(smiles_list, batch_size=10000):
    """Extract RDKit molecular descriptors in batches"""
    logger.info("Extracting RDKit descriptors...")
    descriptors_list = []
    
    for batch_start in range(0, len(smiles_list), batch_size):
        batch_end = min(batch_start + batch_size, len(smiles_list))
        logger.info(f"  Processing batch {batch_start}-{batch_end}/{len(smiles_list)}")
        
        for i in range(batch_start, batch_end):
            smiles = smiles_list[i]
            try:
                mol = Chem.MolFromSmiles(smiles.strip())
                if mol is not None:
                    desc = {
                        'MW': Descriptors.MolWt(mol),
                        'LogP': Crippen.MolLogP(mol),
                        'HBA': Descriptors.NumHAcceptors(mol),
                        'HBD': Descriptors.NumHDonors(mol),
                        'RotBonds': Descriptors.NumRotatableBonds(mol),
                        'NumRings': Descriptors.RingCount(mol),
                        'TPSA': Descriptors.TPSA(mol),
                        'NumAtoms': Descriptors.HeavyAtomCount(mol),
                    }
                else:
                    desc = {k: 0.0 for k in ['MW', 'LogP', 'HBA', 'HBD', 'RotBonds', 'NumRings', 'TPSA', 'NumAtoms']}
            except:
                desc = {k: 0.0 for k in ['MW', 'LogP', 'HBA', 'HBD', 'RotBonds', 'NumRings', 'TPSA', 'NumAtoms']}
            
            descriptors_list.append(desc)
    
    rdkit_descs = pd.DataFrame(descriptors_list)
    logger.info(f"✓ RDKit descriptors extraction complete ({len(rdkit_descs)} compounds)")
    return rdkit_descs

def process_split(split_name):
    """Process a single split (train/val/test)"""
    logger.info(f"\n{'='*80}")
    logger.info(f"PROCESSING {split_name.upper()} SPLIT")
    logger.info(f"{'='*80}\n")
    
    # Load data
    split_file = PROCESSED_DIR / f"{split_name}.csv"
    df = pd.read_csv(split_file)
    smiles_list = df['smiles'].values
    
    logger.info(f"Total compounds in {split_name}: {len(df)}")
    
    # Extract features
    ecfp4_fps = extract_ecfp4(smiles_list)
    maccs_fps = extract_maccs(smiles_list)
    rdkit_descs = extract_rdkit_descriptors(smiles_list)
    
    # Save features
    ecfp4_path = PROCESSED_DIR / f"ecfp4_{split_name}.npy"
    maccs_path = PROCESSED_DIR / f"maccs_{split_name}.npy"
    rdkit_path = PROCESSED_DIR / f"rdkit_desc_{split_name}.csv"
    
    np.save(ecfp4_path, ecfp4_fps)
    np.save(maccs_path, maccs_fps)
    rdkit_descs.to_csv(rdkit_path, index=False)
    
    logger.info(f"\n✓ {split_name.upper()} features saved:")
    logger.info(f"  ECFP4: {ecfp4_path.name} ({ecfp4_fps.nbytes / (1024*1024):.2f} MB)")
    logger.info(f"  MACCS: {maccs_path.name} ({maccs_fps.nbytes / (1024*1024):.2f} MB)")
    logger.info(f"  RDKit: {rdkit_path.name} ({rdkit_descs.memory_usage(deep=True).sum() / (1024*1024):.2f} MB)")
    
    return {
        'split': split_name,
        'n_samples': len(df),
        'ecfp4_shape': ecfp4_fps.shape,
        'maccs_shape': maccs_fps.shape,
        'rdkit_cols': len(rdkit_descs.columns)
    }

def main():
    """Main feature engineering pipeline"""
    logger.info("\n" + "="*80)
    logger.info("ZINC250K FEATURE ENGINEERING")
    logger.info("="*80)
    
    # Ensure directories exist
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Process each split
    results = {}
    for split in ['train', 'val', 'test']:
        results[split] = process_split(split)
    
    # Print summary
    logger.info("\n" + "="*80)
    logger.info("FEATURE ENGINEERING SUMMARY")
    logger.info("="*80 + "\n")
    
    for split, info in results.items():
        logger.info(f"{split.upper()}: {info['n_samples']} samples")
        logger.info(f"  ECFP4: {info['ecfp4_shape']}")
        logger.info(f"  MACCS: {info['maccs_shape']}")
        logger.info(f"  RDKit: {info['rdkit_cols']} features")
    
    logger.info("\n" + "="*80)
    logger.info("✓ ZINC250K FEATURE ENGINEERING COMPLETE")
    logger.info("="*80)

if __name__ == "__main__":
    main()
