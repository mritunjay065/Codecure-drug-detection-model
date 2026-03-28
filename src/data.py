"""
Phase 1: Data Pipeline Module
Handles data loading, validation, canonicalization, and splitting
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import logging
from sklearn.model_selection import train_test_split
from rdkit import Chem
from rdkit.Chem import AllChem
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPipeline:
    """Data loading, validation, and preprocessing pipeline"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(exist_ok=True)

        # Repo root (…/codecure) inferred from src/ location
        self.repo_root = Path(__file__).resolve().parents[1]

    def _resolve_path(self, filename: str) -> Path:
        """Resolve a dataset file path from common locations."""
        candidates = [
            self.data_dir / filename,
            self.repo_root / filename,
            self.repo_root / "data" / filename,
        ]
        for p in candidates:
            if p.exists():
                return p
        # Default: first candidate (for error messaging)
        return candidates[0]

    def load_processed_splits(self) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """Load processed train/val/test splits if they exist."""
        train_path = self.processed_dir / "train.csv"
        val_path = self.processed_dir / "val.csv"
        test_path = self.processed_dir / "test.csv"
        if not (train_path.exists() and val_path.exists() and test_path.exists()):
            return None

        train = pd.read_csv(train_path)
        val = pd.read_csv(val_path)
        test = pd.read_csv(test_path)
        if len(train) == 0 or len(val) == 0 or len(test) == 0:
            return None
        return train, val, test
        
    def load_tox21(self) -> pd.DataFrame:
        """Load Tox21 dataset from CSV"""
        tox21_path = self._resolve_path("tox21.csv")
        if not tox21_path.exists():
            raise FileNotFoundError(f"Tox21 dataset not found at {tox21_path}")
        
        df = pd.read_csv(tox21_path)
        logger.info(f"Loaded Tox21: {len(df)} compounds")
        return df
    
    def load_zinc250k(self) -> pd.DataFrame:
        """Load ZINC250k dataset from CSV"""
        zinc_path = self._resolve_path("250k_rndm_zinc_drugs_clean_3.csv")
        if not zinc_path.exists():
            raise FileNotFoundError(f"ZINC250k dataset not found at {zinc_path}")
        
        df = pd.read_csv(zinc_path)
        logger.info(f"Loaded ZINC250k: {len(df)} compounds")
        return df
    
    def canonicalize_smiles(self, smiles: str) -> Optional[str]:
        """
        Canonicalize SMILES string using RDKit
        Returns None if invalid
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol)
        except:
            return None
    
    def validate_and_clean_tox21(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean Tox21 data
        - Canonicalize SMILES
        - Remove invalid entries
        - Analyze class imbalance
        """
        logger.info("Starting Tox21 validation and cleaning...")
        
        # Identify SMILES column (usually named 'smiles' or 'SMILES')
        smiles_col = None
        for col in ['smiles', 'SMILES', 'Smiles', 'smi']:
            if col in df.columns:
                smiles_col = col
                break
        
        if smiles_col is None:
            raise ValueError("No SMILES column found in Tox21 data")
        
        # Canonicalize SMILES
        logger.info("Canonicalizing SMILES strings...")
        canonical_smiles = []
        valid_indices = []
        
        for idx, smiles in enumerate(df[smiles_col]):
            canonical = self.canonicalize_smiles(str(smiles))
            if canonical is not None:
                canonical_smiles.append(canonical)
                valid_indices.append(idx)
        
        # Filter to valid entries
        df_clean = df.iloc[valid_indices].copy()
        df_clean[smiles_col] = canonical_smiles
        
        logger.info(f"Removed {len(df) - len(df_clean)} invalid SMILES entries")

        # De-duplicate compounds by canonical SMILES.
        # If the same molecule appears multiple times, keep the row with the most
        # available endpoint labels (non-missing). This reduces leakage across splits
        # and improves training/evaluation integrity.
        before_dedup = len(df_clean)
        endpoint_cols = [
            col
            for col in df_clean.columns
            if col not in [smiles_col, 'smiles', 'SMILES', 'Smiles', 'id', 'ID']
        ]
        if endpoint_cols:
            df_clean["_non_missing_labels"] = df_clean[endpoint_cols].notna().sum(axis=1)
            df_clean = (
                df_clean.sort_values("_non_missing_labels", ascending=False)
                .drop_duplicates(subset=[smiles_col], keep="first")
                .drop(columns=["_non_missing_labels"])
            )
        else:
            df_clean = df_clean.drop_duplicates(subset=[smiles_col], keep="first")

        removed_dupes = before_dedup - len(df_clean)
        if removed_dupes > 0:
            logger.info(f"Removed {removed_dupes} duplicate compounds by canonical SMILES")

        logger.info(f"Valid compounds: {len(df_clean)}")
        
        # Analyze class balance per assay
        self._analyze_class_imbalance(df_clean)
        
        return df_clean
    
    def _analyze_class_imbalance(self, df: pd.DataFrame):
        """Analyze and report class imbalance per toxicity assay"""
        # Identify toxicity endpoint columns (usually binary 0/1/NaN)
        endpoint_cols = [col for col in df.columns 
                        if col not in ['smiles', 'SMILES', 'Smiles', 'id', 'ID']]
        
        logger.info("\nClass Imbalance Analysis (per endpoint):")
        logger.info("-" * 60)
        
        for col in endpoint_cols[:12]:  # Focus on main 12 assays
            if col in df.columns:
                # Count non-null values
                valid_count = df[col].notna().sum()
                if valid_count > 0:
                    toxic_count = (df[col] == 1).sum()
                    ratio = toxic_count / valid_count if valid_count > 0 else 0
                    logger.info(f"{col:20s} | Valid: {valid_count:5d} | Toxic: {toxic_count:4d} | Ratio: {ratio:.3f}")
    
    def mask_missing_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preserve missing labels as NaN (do not impute)
        This is critical for proper loss masking during training
        """
        logger.info("Checking for missing labels (NaN will be preserved)...")
        
        endpoint_cols = [col for col in df.columns 
                        if col not in ['smiles', 'SMILES', 'Smiles', 'id', 'ID']]
        
        missing_count = 0
        for col in endpoint_cols[:12]:
            if col in df.columns:
                missing_in_col = df[col].isna().sum()
                if missing_in_col > 0:
                    missing_count += missing_in_col
                    logger.info(f"  {col}: {missing_in_col} missing values (will be masked)")
        
        logger.info(f"Total missing labels: {missing_count} (preserved as NaN)")
        return df
    
    def stratified_split(self, df: pd.DataFrame, 
                        test_size: float = 0.1,
                        val_size: float = 0.1,
                        random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Stratified 80/10/10 split preserving class distribution
        First split: 90/10 for train+val vs test
        Second split: 80/20 of train+val gives us 72/18 or adjust to 88.9/11.1 = 80/10/10
        """
        logger.info(f"Creating stratified train/val/test split...")
        
        # Use first toxicity endpoint for stratification
        endpoint_cols = [col for col in df.columns 
                        if col not in ['smiles', 'SMILES', 'Smiles', 'id', 'ID']]
        
        strat_col = endpoint_cols[0] if endpoint_cols else None
        
        if strat_col is None:
            logger.warning("No toxicity columns found - using random split")
            strat = None
        else:
            # For stratification with NaN values, fill NaN with a marker value
            strat = df[strat_col].fillna(-1)
        
        # First split: 80% train+val, 20% test -> 10% of total
        train_val, test = train_test_split(
            df, 
            test_size=0.1,
            random_state=random_state,
            stratify=strat
        )
        
        # Second split: of the 80%, split into train (80%) and val (20%)
        # This gives us 64% train, 16% val, 20% test
        # Adjust to get 80/10/10: train_size should be 80/(80+20)*remaining = 0.888...
        strat_train = train_val[strat_col].fillna(-1) if strat_col else None
        
        train, val = train_test_split(
            train_val,
            test_size=0.125,  # 10% of 80% = 10% of total
            random_state=random_state,
            stratify=strat_train
        )
        
        logger.info(f"Train set: {len(train)} compounds ({len(train)/len(df)*100:.1f}%)")
        logger.info(f"Val set:   {len(val)} compounds ({len(val)/len(df)*100:.1f}%)")
        logger.info(f"Test set:  {len(test)} compounds ({len(test)/len(df)*100:.1f}%)")
        
        return train, val, test
    
    def compute_class_weights(self, df: pd.DataFrame) -> Dict[int, float]:
        """
        Compute class weights for loss balancing per endpoint
        Returns dictionary of weights for binary classification
        """
        endpoint_cols = [col for col in df.columns 
                        if col not in ['smiles', 'SMILES', 'Smiles', 'id', 'ID']]
        
        class_weights_dict = {}
        
        for col in endpoint_cols[:12]:
            if col in df.columns and df[col].notna().sum() > 0:
                # Extract binary labels
                y = df[col].dropna().values
                
                # Compute weight as inverse of class frequency
                n_samples = len(y)
                n_pos = (y == 1).sum()
                n_neg = (y == 0).sum()
                
                if n_pos > 0 and n_neg > 0:
                    weight_zero = n_pos / n_samples
                    weight_one = n_neg / n_samples
                    
                    class_weights_dict[col] = {
                        0: weight_zero,
                        1: weight_one
                    }
        
        logger.info(f"Computed class weights for {len(class_weights_dict)} endpoints")
        return class_weights_dict
    
    def save_splits(self, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
        """Save train/val/test splits to CSV"""
        train.to_csv(self.processed_dir / "train.csv", index=False)
        val.to_csv(self.processed_dir / "val.csv", index=False)
        test.to_csv(self.processed_dir / "test.csv", index=False)
        
        logger.info(f"Saved splits to {self.processed_dir}")
    
    def run_phase1(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """Execute complete Phase 1 pipeline"""
        logger.info("=" * 70)
        logger.info("PHASE 1: Setup and Data Pipeline (0-3 hours)")
        logger.info("=" * 70)
        
        # Load and validate Tox21 (or fall back to processed splits)
        logger.info("\n[1/6] Loading Tox21 dataset...")
        try:
            tox21_df = self.load_tox21()
        except FileNotFoundError as e:
            logger.warning(str(e))
            logger.warning("Raw tox21.csv missing; falling back to existing processed splits in data/processed/")
            splits = self.load_processed_splits()
            if splits is None:
                raise
            train, val, test = splits
            logger.info(f"Loaded processed splits: train={len(train)}, val={len(val)}, test={len(test)}")
            logger.info("\n[5/6] Computing class weights...")
            class_weights = self.compute_class_weights(train)
            logger.info("\n" + "=" * 70)
            logger.info("PHASE 1 COMPLETE ✓ (processed-split fallback)")
            logger.info("=" * 70)
            return train, val, test, class_weights
        
        logger.info("\n[2/6] Validating and cleaning Tox21...")
        tox21_clean = self.validate_and_clean_tox21(tox21_df)
        
        logger.info("\n[3/6] Masking missing labels...")
        tox21_clean = self.mask_missing_labels(tox21_clean)
        
        logger.info("\n[4/6] Creating stratified train/val/test split...")
        train, val, test = self.stratified_split(tox21_clean)
        
        logger.info("\n[5/6] Computing class weights...")
        class_weights = self.compute_class_weights(train)
        
        logger.info("\n[6/6] Saving processed data...")
        self.save_splits(train, val, test)
        
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1 COMPLETE ✓")
        logger.info("=" * 70)
        
        return train, val, test, class_weights


if __name__ == "__main__":
    pipeline = DataPipeline("data")
    train, val, test, class_weights = pipeline.run_phase1()
