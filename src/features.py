"""
Phase 2: Feature Engineering Module
Computes molecular fingerprints, descriptors, and graph features
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict
import logging
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski, rdMolDescriptors
from rdkit.Chem import Draw
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineering:
    """Compute molecular fingerprints and descriptors"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(exist_ok=True)

        # Avoid spamming logs during batch feature generation.
        self._rdkit_desc_warn_count = 0
    
    def compute_ecfp4(self, smiles: str, radius: int = 2, n_bits: int = 2048) -> Optional[np.ndarray]:
        """Compute Extended Connectivity Fingerprint (ECFP4)"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            # Prefer the modern RDKit API to avoid deprecation warnings.
            try:
                from rdkit.Chem import rdFingerprintGenerator
                gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=int(n_bits))
            except Exception:
                # Fallback for older builds.
                try:
                    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=int(n_bits))
                except TypeError:
                    gen = AllChem.GetMorganGenerator(radius=radius, nBits=int(n_bits))
            fp = gen.GetFingerprint(mol)
            return np.array(fp)
        except:
            return None
    
    def compute_maccs(self, smiles: str) -> Optional[np.ndarray]:
        """Compute MACCS Keys (167-bit structural keys)"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            try:
                from rdkit.Chem import MACCSkeys
                fp = MACCSkeys.GenMACCSKeys(mol)
                return np.array(fp)
            except ImportError:
                logger.warning("MACCSkeys not available, skipping MACCS computation")
                return None
        except Exception as e:
            logger.debug(f"Error computing MACCS: {e}")
            return None
    
    def compute_rdkit_descriptors(self, smiles: str) -> Optional[np.ndarray]:
        """
        Compute a stable set of 29 RDKit-derived 2D descriptors.

        Important:
        - We avoid relying on non-existent/deprecated Descriptors attributes (e.g., Descriptors.NumAtoms).
        - We use robust APIs: Lipinski, rdMolDescriptors, and core Mol methods.
        - If a descriptor fails, we fall back to 0.0 but emit a limited warning so failures are not silent.

        Returns descriptor vector of length 29.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            failures = []

            def _calc(name: str, fn, default: float = 0.0) -> float:
                try:
                    v = fn()
                    if v is None:
                        return float(default)
                    v = float(v)
                    if np.isnan(v) or np.isinf(v):
                        return float(default)
                    return v
                except Exception:
                    failures.append(name)
                    return float(default)

            def _count_smarts(smarts: str) -> int:
                patt = Chem.MolFromSmarts(smarts)
                if patt is None:
                    return 0
                return int(len(mol.GetSubstructMatches(patt)))

            # Functional group counts (SMARTS)
            num_esters = _count_smarts("[CX3](=O)[OX2H0][#6]")
            num_sulfides = _count_smarts("[SX2]([#6])[#6]")
            num_sulfonamides = _count_smarts("[SX4](=O)(=O)[NX3]")

            # SpherocityIndex is not consistently available as a 2D descriptor across RDKit builds;
            # if missing, fall back to FractionCSP3 (stable and informative).
            spherocity_fn = getattr(Descriptors, "SpherocityIndex", None)
            if callable(spherocity_fn):
                spherocity_val = _calc("SpherocityIndex", lambda: spherocity_fn(mol), default=0.0)
            else:
                spherocity_val = _calc("FractionCSP3", lambda: Descriptors.FractionCSP3(mol), default=0.0)

            amide_fn = getattr(rdMolDescriptors, "CalcNumAmideBonds", None)
            if callable(amide_fn):
                num_amide_bonds = _calc("NumAmideBonds", lambda: amide_fn(mol), default=0.0)
            else:
                num_amide_bonds = _calc("NumAmideBonds", lambda: Lipinski.NumAmideBonds(mol), default=0.0)

            desc_values = [
                # Molecular weight and size
                _calc("MolWt", lambda: Descriptors.MolWt(mol)),
                _calc("NumAtoms", lambda: mol.GetNumAtoms()),
                _calc("NumHeavyAtoms", lambda: mol.GetNumHeavyAtoms()),
                _calc("NumRotatableBonds", lambda: Lipinski.NumRotatableBonds(mol)),
                _calc("NumHBD", lambda: Lipinski.NumHDonors(mol)),
                _calc("NumHBA", lambda: Lipinski.NumHAcceptors(mol)),
                _calc("NumAromaticRings", lambda: Lipinski.NumAromaticRings(mol)),
                _calc("NumSaturatedRings", lambda: Lipinski.NumSaturatedRings(mol)),

                # Lipophilicity
                _calc("MolLogP", lambda: Crippen.MolLogP(mol)),

                # Polarity / surface
                _calc("TPSA", lambda: Descriptors.TPSA(mol)),
                _calc("LabuteASA", lambda: Descriptors.LabuteASA(mol)),
                float(spherocity_val),

                # Electronic properties
                _calc("NumValenceElectrons", lambda: Descriptors.NumValenceElectrons(mol)),
                _calc("NumRadicalElectrons", lambda: Descriptors.NumRadicalElectrons(mol)),

                # Connectivity (Chi indices)
                _calc("Chi0", lambda: Descriptors.Chi0(mol)),
                _calc("Chi1", lambda: Descriptors.Chi1(mol)),
                _calc("Chi2n", lambda: Descriptors.Chi2n(mol)),
                _calc("Chi3n", lambda: Descriptors.Chi3n(mol)),
                _calc("Chi4n", lambda: Descriptors.Chi4n(mol)),

                # Topology / information
                _calc("BertzCT", lambda: Descriptors.BertzCT(mol)),
                _calc("Ipc", lambda: Descriptors.Ipc(mol)),

                # Ring-related counts
                _calc("RingCount", lambda: Descriptors.RingCount(mol)),
                _calc("NumBridgeheadAtoms", lambda: rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
                _calc("NumSpiroAtoms", lambda: rdMolDescriptors.CalcNumSpiroAtoms(mol)),

                # Bond / motif counts
                float(num_amide_bonds),
                float(num_sulfides),
                float(num_sulfonamides),
                float(num_esters),
            ]

            # Ensure fixed length
            if len(desc_values) != 29:
                # Defensive: should never happen, but keep downstream stable.
                desc_values = (desc_values + [0.0] * 29)[:29]

            if failures:
                wc = int(getattr(self, "_rdkit_desc_warn_count", 0))
                if wc < 5:
                    logger.warning(
                        f"RDKit descriptor(s) failed for SMILES (falling back to 0): {failures}"
                    )
                    setattr(self, "_rdkit_desc_warn_count", wc + 1)

            return np.asarray(desc_values, dtype=np.float32)
        except:
            return None
    
    def compute_logp_qed_sas(self, smiles: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Compute logP, QED, and SAS from ZINC dataset properties
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None, None, None
            
            # LogP
            logp = Crippen.MolLogP(mol)
            
            # QED (Quantitative Estimate of Drug-likeness)
            try:
                from rdkit.Chem import QED
                qed = QED.default(mol)
            except (ImportError, Exception):
                qed = None
            
            # SAS (Synthetic Accessibility Score)
            try:
                from rdkit.Contrib.SA_Score import sascorer
                # RDKit's contrib SAS scorer calls deprecated Morgan fingerprint APIs internally
                # in some RDKit builds, which emits spammy messages via RDKit's C++ logger
                # (e.g., "DEPRECATION WARNING: please use MorganGenerator").
                # Those messages are not Python DeprecationWarnings, so we locally disable the
                # RDKit warning log channel only while computing SAS.
                try:
                    from rdkit import RDLogger
                    RDLogger.DisableLog('rdApp.warning')
                    try:
                        sas = sascorer.calculateScore(mol)
                    finally:
                        RDLogger.EnableLog('rdApp.warning')
                except Exception:
                    sas = sascorer.calculateScore(mol)
            except (ImportError, Exception):
                sas = None
            
            return logp, qed, sas
        except Exception as e:
            logger.warning(f"Error in logp/qed/sas computation: {e}")
            return None, None, None
    
    def compute_all_descriptors_batch(self, df: pd.DataFrame, 
                                      smiles_col: str = 'smiles') -> pd.DataFrame:
        """
        Compute all descriptors for a batch of compounds
        Returns dataframe with descriptor columns
        """
        logger.info(f"Computing descriptors for {len(df)} compounds...")
        
        # Identify SMILES column
        if smiles_col not in df.columns:
            for col in ['smiles', 'SMILES', 'Smiles', 'smi']:
                if col in df.columns:
                    smiles_col = col
                    break
        
        results = {
            'ecfp4': [],
            'maccs': [],
            'rdkit_desc': [],
            'logp': [],
            'qed': [],
            'sas': []
        }
        
        for idx, smiles in enumerate(df[smiles_col]):
            if (idx + 1) % 500 == 0:
                logger.info(f"  Progress: {idx + 1}/{len(df)}")
            
            # ECFP4
            ecfp4 = self.compute_ecfp4(str(smiles))
            results['ecfp4'].append(ecfp4)
            
            # MACCS
            maccs = self.compute_maccs(str(smiles))
            results['maccs'].append(maccs)
            
            # RDKit descriptors
            rdkit_desc = self.compute_rdkit_descriptors(str(smiles))
            results['rdkit_desc'].append(rdkit_desc)
            
            # LogP, QED, SAS
            logp, qed, sas = self.compute_logp_qed_sas(str(smiles))
            results['logp'].append(logp)
            results['qed'].append(qed)
            results['sas'].append(sas)
        
        logger.info(f"Completed descriptor computation")
        
        # Convert to proper feature matrix format
        return results, smiles_col
    
    def save_features(self, feature_dict: Dict, dataset_name: str = 'train'):
        """Save computed features to disk"""
        for feat_name, feat_list in feature_dict.items():
            try:
                if feat_name in ['logp', 'qed', 'sas']:
                    # Simple scalar features - handle None values
                    arr = np.array([f if f is not None else 0.0 for f in feat_list], dtype=np.float32)
                else:
                    # Fingerprint/descriptor arrays - pad to consistent size
                    if feat_name == 'ecfp4':
                        arr = np.array([f if f is not None else np.zeros(2048) for f in feat_list], dtype=np.uint8)
                    elif feat_name == 'maccs':
                        arr = np.array([f if f is not None else np.zeros(167) for f in feat_list], dtype=np.uint8)
                    else:  # rdkit_desc (29 dimensions)
                        arr = np.array([f if f is not None else np.zeros(29) for f in feat_list], dtype=np.float32)
                
                path = self.processed_dir / f"{feat_name}_{dataset_name}.npy"
                np.save(path, arr)
                logger.info(f"Saved {feat_name}: {arr.shape} to {path}")
            except Exception as e:
                logger.error(f"Error saving {feat_name}: {e}")
    
    def create_graph_data(self, df: pd.DataFrame, smiles_col: str = 'smiles'):
        """
        Create PyTorch Geometric graph data for GNN models
        This will be used by D-MPNN (Chemprop) later
        """
        logger.info("Creating graph data for GNN models...")
        
        try:
            import torch
            from torch_geometric.data import Data
            import pickle
        except Exception as e:
            # Some environments have a CUDA-enabled torch build without the required DLLs.
            # Tree-model features do not require torch; skip graph generation safely.
            logger.warning(f"Graph data creation skipped (torch/pyg import failed): {type(e).__name__}: {e}")
            return
        
        try:
            graph_dir = self.processed_dir / "graph_data"
            graph_dir.mkdir(exist_ok=True)
            
            graph_list = []
            failed_count = 0
            
            for idx, smiles in enumerate(df[smiles_col]):
                if (idx + 1) % 500 == 0:
                    logger.info(f"  Progress: {idx + 1}/{len(df)}")
                
                try:
                    mol = Chem.MolFromSmiles(str(smiles))
                    if mol is None or mol.GetNumAtoms() == 0:
                        failed_count += 1
                        continue
                    
                    # Create node features (atom features)
                    x_list = []
                    for atom in mol.GetAtoms():
                        atom_features = [
                            float(atom.GetAtomicNum()),
                            float(atom.GetTotalDegree()),
                            float(atom.GetFormalCharge()),
                            float(atom.GetHybridization()),
                            float(int(atom.GetIsAromatic())),
                            float(atom.GetTotalNumHs()),
                        ]
                        x_list.append(atom_features)
                    
                    x = torch.tensor(x_list, dtype=torch.float)
                    
                    # Create edge list
                    edge_indices = []
                    for bond in mol.GetBonds():
                        start = bond.GetBeginAtomIdx()
                        end = bond.GetEndAtomIdx()
                        edge_indices.append([start, end])
                        edge_indices.append([end, start])  # Undirected
                    
                    if edge_indices:
                        edge_index = torch.tensor(edge_indices, dtype=torch.long).T
                    else:
                        edge_index = torch.zeros((2, 0), dtype=torch.long)
                    
                    graph_data = Data(x=x, edge_index=edge_index, smiles=smiles, idx=idx)
                    graph_list.append(graph_data)
                    
                except Exception as e:
                    failed_count += 1
                    logger.debug(f"Failed to create graph for compound {idx}: {e}")
                    continue
            
            logger.info(f"Created {len(graph_list)} graph objects ({failed_count} failed)")
            
            # Save as pickle file for later loading
            pickle_path = graph_dir / "graphs.pkl"
            with open(pickle_path, 'wb') as f:
                pickle.dump(graph_list, f)
            
            logger.info(f"Saved graphs to {pickle_path}")
            
        except Exception as e:
            logger.error(f"Error creating graph data: {e}")
    
    def run_phase2(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Execute complete Phase 2 pipeline"""
        logger.info("=" * 70)
        logger.info("PHASE 2: Feature Engineering")
        logger.info("=" * 70)
        
        # Process each dataset
        for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
            logger.info(f"\n[Feature Extraction] Processing {name} set ({len(df)} compounds)...")
            
            try:
                features_dict, smiles_col = self.compute_all_descriptors_batch(df)
                self.save_features(features_dict, name)
                
                if name == 'train':
                    logger.info(f"\n[Graph Data] Creating graph representations for GNN models...")
                    self.create_graph_data(df, smiles_col)
            except Exception as e:
                logger.error(f"Error processing {name} set: {e}")
                raise
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ PHASE 2 COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Features saved to: {self.processed_dir}/")
        logger.info("Feature dimensions: ECFP4(2048) + MACCS(167) + RDKit(29) + scalars(3) = 2247 total")

if __name__ == "__main__":
    # This will be called after Phase 1
    pass
