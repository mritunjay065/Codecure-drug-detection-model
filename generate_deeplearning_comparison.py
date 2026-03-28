"""
Generate comparison report between ChemBERTa and D-MPNN predictions
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent


def generate_comparison_report():
    """Generate side-by-side comparison of ChemBERTa and D-MPNN predictions"""
    
    logger.info("\n" + "="*100)
    logger.info("COMPREHENSIVE DEEP LEARNING MODEL COMPARISON REPORT")
    logger.info("="*100 + "\n")
    
    # Load prediction files
    chemberta_file = REPO_DIR / "chemberta_predictions.csv"
    dmpnn_file = REPO_DIR / "dmpnn_predictions.csv"
    
    if not chemberta_file.exists():
        logger.error(f"ChemBERTa predictions not found: {chemberta_file}")
        return
    
    if not dmpnn_file.exists():
        logger.error(f"D-MPNN predictions not found: {dmpnn_file}")
        return
    
    # Read data
    df_chemberta = pd.read_csv(chemberta_file)
    df_dmpnn = pd.read_csv(dmpnn_file)
    
    logger.info(f"✓ Loaded ChemBERTa predictions (NR-AR endpoint)")
    logger.info(f"✓ Loaded D-MPNN predictions (NR-ER endpoint)\n")
    
    # Merge on SMILES
    df_combined = df_chemberta[['SMILES', 'NR-AR', 'Risk_Level']].copy()
    df_combined.columns = ['SMILES', 'ChemBERTa_NR-AR_Prob', 'ChemBERTa_Risk']
    
    df_dmpnn_subset = df_dmpnn[['SMILES', 'NR-ER', 'Risk_Level']].copy()
    df_dmpnn_subset.columns = ['SMILES', 'D-MPNN_NR-ER_Prob', 'D-MPNN_Risk']
    
    df_combined = df_combined.merge(df_dmpnn_subset, on='SMILES', how='outer')
    
    # Add molecular properties from D-MPNN file
    df_props = df_dmpnn[['SMILES', 'MW', 'LogP', 'HBA', 'HBD', 'Num_Atoms', 'Num_Bonds']].copy()
    df_combined = df_combined.merge(df_props, on='SMILES', how='left')
    
    logger.info("="*100)
    logger.info("DETAILED PREDICTION COMPARISON")
    logger.info("="*100 + "\n")
    
    # Display combined table
    for idx, row in df_combined.iterrows():
        logger.info(f"\n[{idx + 1}] SMILES: {row['SMILES']}")
        logger.info(f"    Molecular Properties:")
        logger.info(f"      MW: {row['MW']:.2f} | LogP: {row['LogP']:.2f} | HBA: {int(row['HBA'])} | HBD: {int(row['HBD'])} | Atoms: {int(row['Num_Atoms'])} | Bonds: {int(row['Num_Bonds'])}")
        logger.info(f"    ChemBERTa (NR-AR endpoint):")
        logger.info(f"      Probability: {row['ChemBERTa_NR-AR_Prob']:.4f} → Risk: {row['ChemBERTa_Risk']}")
        logger.info(f"    D-MPNN (NR-ER endpoint, Graph Neural Network):")
        logger.info(f"      Probability: {row['D-MPNN_NR-ER_Prob']:.4f} → Risk: {row['D-MPNN_Risk']}")
    
    # Generate statistics table
    logger.info(f"\n{'='*100}")
    logger.info("MODEL PERFORMANCE STATISTICS")
    logger.info(f"{'='*100}\n")
    
    logger.info(f"ChemBERTa Model (NR-AR endpoint):")
    logger.info(f"  Mean Probability: {df_combined['ChemBERTa_NR-AR_Prob'].mean():.4f}")
    logger.info(f"  Std Dev: {df_combined['ChemBERTa_NR-AR_Prob'].std():.4f}")
    logger.info(f"  Range: [{df_combined['ChemBERTa_NR-AR_Prob'].min():.4f}, {df_combined['ChemBERTa_NR-AR_Prob'].max():.4f}]")
    logger.info(f"  Risk Distribution:")
    for risk in df_combined['ChemBERTa_Risk'].unique():
        count = (df_combined['ChemBERTa_Risk'] == risk).sum()
        logger.info(f"    {risk}: {count}")
    
    logger.info(f"\nD-MPNN Model (NR-ER endpoint, Graph Neural Network):")
    logger.info(f"  Mean Probability: {df_combined['D-MPNN_NR-ER_Prob'].mean():.4f}")
    logger.info(f"  Std Dev: {df_combined['D-MPNN_NR-ER_Prob'].std():.4f}")
    logger.info(f"  Range: [{df_combined['D-MPNN_NR-ER_Prob'].min():.4f}, {df_combined['D-MPNN_NR-ER_Prob'].max():.4f}]")
    logger.info(f"  Risk Distribution:")
    for risk in df_combined['D-MPNN_Risk'].unique():
        count = (df_combined['D-MPNN_Risk'] == risk).sum()
        logger.info(f"    {risk}: {count}")
    
    # Correlation between models
    logger.info(f"\n{'='*100}")
    logger.info("MODEL CORRELATION ANALYSIS")
    logger.info(f"{'='*100}\n")
    
    correlation = df_combined['ChemBERTa_NR-AR_Prob'].corr(df_combined['D-MPNN_NR-ER_Prob'])
    logger.info(f"Pearson Correlation between ChemBERTa & D-MPNN: {correlation:.4f}")
    
    if correlation < 0.3:
        logger.info(f"  → Low correlation: Models use different prediction patterns")
    elif correlation < 0.7:
        logger.info(f"  → Moderate correlation: Some agreement but different focuses")
    else:
        logger.info(f"  → High correlation: Models show similar prediction patterns")
    
    # Agreement analysis
    logger.info(f"\nRisk Level Agreement Analysis:")
    
    # Map risk levels to numeric scale for comparison
    risk_scale = {"LOW": 0, "MODERATE": 1, "TOXIC": 2, "HIGHLY TOXIC": 3}
    df_combined['ChemBERTa_Risk_Score'] = df_combined['ChemBERTa_Risk'].map(risk_scale)
    df_combined['D-MPNN_Risk_Score'] = df_combined['D-MPNN_Risk'].map(risk_scale)
    
    agreement = (df_combined['ChemBERTa_Risk_Score'] == df_combined['D-MPNN_Risk_Score']).sum()
    disagreement = len(df_combined) - agreement
    
    logger.info(f"  Exact agreement: {agreement}/{len(df_combined)} ({100*agreement/len(df_combined):.1f}%)")
    logger.info(f"  Disagreement: {disagreement}/{len(df_combined)} ({100*disagreement/len(df_combined):.1f}%)")
    
    # Predictions with highest discrepancy
    logger.info(f"\nHighest Discrepancies Between Models:")
    df_combined['Risk_Discrepancy'] = np.abs(df_combined['ChemBERTa_Risk_Score'] - df_combined['D-MPNN_Risk_Score'])
    df_discrepancies = df_combined[df_combined['Risk_Discrepancy'] > 0].sort_values('Risk_Discrepancy', ascending=False)
    
    if len(df_discrepancies) > 0:
        for _, row in df_discrepancies.iterrows():
            logger.info(f"  • {row['SMILES']}")
            logger.info(f"    ChemBERTa: {row['ChemBERTa_Risk']} ({row['ChemBERTa_NR-AR_Prob']:.4f})")
            logger.info(f"    D-MPNN:    {row['D-MPNN_Risk']} ({row['D-MPNN_NR-ER_Prob']:.4f})")
    else:
        logger.info(f"  Models are in perfect agreement!")
    
    # Model characteristics
    logger.info(f"\n{'='*100}")
    logger.info("MODEL CHARACTERISTICS & USE CASES")
    logger.info(f"{'='*100}\n")
    
    logger.info("ChemBERTa (Transformer-based):")
    logger.info("  • Architecture: Pre-trained transformer model for SMILES")
    logger.info("  • Learns: Chemical language patterns, functional groups, molecular context")
    logger.info("  • Advantages:")
    logger.info("    - Can learn complex chemical relationships")
    logger.info("    - Transfer learning from pre-trained model")
    logger.info("    - Interpretable through attention mechanisms")
    logger.info(f"  • Current Results (NR-AR): Mean P = {df_combined['ChemBERTa_NR-AR_Prob'].mean():.4f}")
    logger.info(f"    Prediction distribution: More conservative (lower probabilities)")
    
    logger.info("\nD-MPNN (Graph Neural Network):")
    logger.info("  • Architecture: Directed Message Passing Neural Network on molecular graphs")
    logger.info("  • Learns: Spatial atomic relationships, bond properties, 3D structure effects")
    logger.info("  • Advantages:")
    logger.info("    - Captures molecular topology and 3D geometry")
    logger.info("    - Effective for property prediction")
    logger.info("    - Generalizes well to structural variations")
    logger.info(f"  • Current Results (NR-ER): Mean P = {df_combined['D-MPNN_NR-ER_Prob'].mean():.4f}")
    logger.info(f"    Prediction distribution: More varied (higher range)")
    
    # Consensus predictions
    logger.info(f"\n{'='*100}")
    logger.info("CONSENSUS & ENSEMBLE PREDICTIONS")
    logger.info(f"{'='*100}\n")
    
    logger.info("By combining both models, we get ensemble predictions:\n")
    df_combined['Ensemble_Mean'] = (df_combined['ChemBERTa_NR-AR_Prob'] + df_combined['D-MPNN_NR-ER_Prob']) / 2
    df_combined['Ensemble_Risk'] = df_combined['Ensemble_Mean'].apply(
        lambda x: "HIGHLY TOXIC" if x > 0.75 else ("TOXIC" if x > 0.5 else ("MODERATE" if x > 0.25 else "LOW"))
    )
    
    for idx, row in df_combined.iterrows():
        logger.info(f"{idx + 1}. {row['SMILES']}")
        logger.info(f"   ChemBERTa: {row['ChemBERTa_NR-AR_Prob']:.4f} | D-MPNN: {row['D-MPNN_NR-ER_Prob']:.4f}")
        logger.info(f"   Ensemble: {row['Ensemble_Mean']:.4f} → {row['Ensemble_Risk']}\n")
    
    # Save comprehensive results
    output_file = REPO_DIR / "deep_learning_comparison_report.csv"
    cols_to_save = ['SMILES', 'ChemBERTa_NR-AR_Prob', 'ChemBERTa_Risk', 
                    'D-MPNN_NR-ER_Prob', 'D-MPNN_Risk', 'Ensemble_Mean', 'Ensemble_Risk',
                    'MW', 'LogP', 'HBA', 'HBD', 'Num_Atoms', 'Num_Bonds']
    df_combined[cols_to_save].to_csv(output_file, index=False)
    logger.info(f"\n✓ Comprehensive report saved to: {output_file}")
    
    logger.info(f"\n{'='*100}")
    logger.info("ANALYSIS COMPLETE")
    logger.info(f"{'='*100}\n")


if __name__ == "__main__":
    generate_comparison_report()
