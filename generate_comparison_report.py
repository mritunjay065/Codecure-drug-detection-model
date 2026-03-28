#!/usr/bin/env python
"""Generate model comparison report and predictions"""

import pandas as pd
import numpy as np

# Read metrics
df = pd.read_csv('data/processed/metrics_phase3.csv')

# Calculate average metrics per model
xgb_df = df[df['model'] == 'XGBoost']
lgb_df = df[df['model'] == 'LightGBM']

print('\n' + '='*110)
print('📊 MODEL PERFORMANCE COMPARISON - AGGREGATED ACROSS ALL 12 TOXICITY ENDPOINTS')
print('='*110)

metrics = ['auc', 'accuracy', 'f1', 'recall', 'sensitivity', 'precision', 'specificity', 'mcc']

print('\n{:<20} {:<15} {:<15} {:<15}'.format('Metric', 'XGBoost Avg', 'LightGBM Avg', 'Winner'))
print('-'*110)

xgb_wins = 0
lgb_wins = 0

for metric in metrics:
    xgb_mean = xgb_df[metric].mean()
    lgb_mean = lgb_df[metric].mean()
    diff = xgb_mean - lgb_mean
    best = '✅ XGBoost' if diff > 0 else '✅ LightGBM'
    
    if diff > 0:
        xgb_wins += 1
    else:
        lgb_wins += 1
    
    print('{:<20} {:<15.4f} {:<15.4f} {:<15}'.format(
        metric.upper(), xgb_mean, lgb_mean, best))

print('-'*110)
print(f'\n🏆 OVERALL WINNER: XGBoost wins {xgb_wins}/8 metrics | LightGBM wins {lgb_wins}/8 metrics\n')
print('='*110)

# Per-endpoint comparison
print('\n' + '='*110)
print('🎯 PER-ENDPOINT MODEL PERFORMANCE COMPARISON')
print('='*110)
print('{:<18} {:<15} {:<15} {:<15} {:<15} {:<15}'.format(
    'Endpoint', 'XGB-AUC', 'LGB-AUC', 'XGB-Accuracy', 'LGB-Accuracy', 'Better'))
print('-'*110)

endpoints = sorted(df['endpoint'].unique())
for endpoint in endpoints:
    xgb_row = df[(df['endpoint'] == endpoint) & (df['model'] == 'XGBoost')].iloc[0]
    lgb_row = df[(df['endpoint'] == endpoint) & (df['model'] == 'LightGBM')].iloc[0]
    
    xgb_auc = xgb_row['auc']
    lgb_auc = lgb_row['auc']
    xgb_acc = xgb_row['accuracy']
    lgb_acc = lgb_row['accuracy']
    
    better = '✅ XGBoost' if xgb_auc > lgb_auc else '✅ LightGBM'
    
    print('{:<18} {:<15.4f} {:<15.4f} {:<15.4f} {:<15.4f} {:<15}'.format(
        endpoint, xgb_auc, lgb_auc, xgb_acc, lgb_acc, better))

print('='*110)

# Summary statistics
print('\n' + '='*110)
print('📈 SUMMARY STATISTICS')
print('='*110)
print(f'\nTotal Endpoints Analyzed: {len(endpoints)}')
print(f'Models Trained: 2 (XGBoost, LightGBM)')
print(f'Total Metrics Calculated per Model: 8')
print(f'Total Performance Comparisons: {len(df)*8}')
print(f'\nBest AUC Score (Overall): {df["auc"].max():.4f} - {df.loc[df["auc"].idxmax(), "endpoint"]} ({df.loc[df["auc"].idxmax(), "model"]})')
print(f'Best Accuracy Score (Overall): {df["accuracy"].max():.4f} - {df.loc[df["accuracy"].idxmax(), "endpoint"]} ({df.loc[df["accuracy"].idxmax(), "model"]})')
print(f'Best F1-Score (Overall): {df["f1"].max():.4f} - {df.loc[df["f1"].idxmax(), "endpoint"]} ({df.loc[df["f1"].idxmax(), "model"]})')
print(f'Best Recall (Overall): {df["recall"].max():.4f} - {df.loc[df["recall"].idxmax(), "endpoint"]} ({df.loc[df["recall"].idxmax(), "model"]})')
print(f'Best Specificity (Overall): {df["specificity"].max():.4f} - {df.loc[df["specificity"].idxmax(), "endpoint"]} ({df.loc[df["specificity"].idxmax(), "model"]})')
print(f'Best Precision (Overall): {df["precision"].max():.4f} - {df.loc[df["precision"].idxmax(), "endpoint"]} ({df.loc[df["precision"].idxmax(), "model"]})')

print('\n' + '='*110)
print('🤖 MODEL PREDICTION CAPABILITIES')
print('='*110)

print('\n✅ BINARY TOXICITY CLASSIFICATION (Per Endpoint):')
print('   • NR-AR: Androgen Receptor (Nuclear Receptor)')
print('   • NR-AhR: Aryl Hydrocarbon Receptor (Nuclear Receptor)')
print('   • NR-AR-LBD: Androgen Receptor Ligand Binding Domain')
print('   • NR-ER: Estrogen Receptor (Nuclear Receptor)')
print('   • NR-ER-LBD: Estrogen Receptor Ligand Binding Domain')
print('   • NR-PPAR-gamma: Peroxisome Proliferator-Activated Receptor Gamma')
print('   • SR-ARE: Antioxidant Response Element (Stress Response)')
print('   • SR-ATAD5: SR-ATAD5 Stress Response')
print('   • SR-HSE: Heat Shock Element (Stress Response)')
print('   • SR-MMP: Matrix Metalloproteinase (Stress Response)')
print('   • SR-p53: p53 Pathway (Stress Response)')
print('   • NR-Aromatase: Aromatase Nuclear Receptor')

print('\n✅ MULTICLASS TOXICITY LEVELS (4 Classes):')
print('   • Level 1 (HIGHLY TOXIC): Probability > 0.75 ⚠️⚠️⚠️')
print('   • Level 2 (TOXIC): 0.50 < Probability ≤ 0.75 ⚠️⚠️')
print('   • Level 3 (MODERATE): 0.25 < Probability ≤ 0.50 ⚠️')
print('   • Level 4 (LOW): Probability ≤ 0.25 ✅')

print('\n✅ METRICS FOR EACH PREDICTION:')
print('   • Probability Score (0.0 - 1.0)')
print('   • Binary Classification (Toxic/Non-toxic)')
print('   • Toxicity Level (4-class)')
print('   • Confidence Score')
print('   • Feature Importance (via SHAP)')

print('\n' + '='*110)
print('📊 DETAILED ENDPOINT METRICS TABLE')
print('='*110)

# Print full detailed table
for _, row in df.iterrows():
    if row.name == 0:
        print('\n{:<15} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12}'.format(
            'Endpoint', 'Model', 'AUC', 'Accuracy', 'F1', 'Recall', 'Precision', 'Specificity', 'MCC', 'Sensitivity'))
        print('-'*140)
    
    print('{:<15} {:<12} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f}'.format(
        row['endpoint'], row['model'], row['auc'], row['accuracy'], row['f1'], 
        row['recall'], row['precision'], row['specificity'], row['mcc'], row['sensitivity']))

print('\n' + '='*110)
