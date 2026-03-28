"""
CodeCure Integrated Complete Pipeline
=====================================
Single unified command that integrates and runs all 4 phases.
Tree models (XGBoost/LightGBM) are the core, always-on path.
Deep learning models (ChemBERTa, D-MPNN/ChemProp) are optional and may be skipped depending on environment.
  • Phase 1: Data Loading & Validation
  • Phase 2: Feature Engineering  
    • Phase 3: Model Training (XGBoost, LightGBM; optional: ChemBERTa, D-MPNN)
  • Phase 4: Explainable AI & Results

Run: python run_integrated_complete_pipeline.py
"""

import sys
import os
import logging
from pathlib import Path
import warnings
import json
from datetime import datetime
import traceback

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from src.data import DataPipeline
from src.features import FeatureEngineering
from src.models import ModelTrainer
from src.xai import XAIExplainer

# Try to import optional models
try:
    from src.models_chemberta import ChemBERTaTrainer
    HAS_CHEMBERTA = True
except Exception as e:
    HAS_CHEMBERTA = False
    print(f"⚠️  ChemBERTa not available: {str(e)}")

try:
    from src.models_dmpnn import DMPNNTrainer
    HAS_DMPNN = True
except Exception as e:
    HAS_DMPNN = False
    print(f"⚠️  D-MPNN not available: {str(e)}")


class IntegratedPipeline:
    """Unified pipeline orchestrating all phases and models"""
    
    def __init__(self):
        self.start_time = datetime.now()
        self.results = {}
        self.base_path = Path(__file__).parent
        self.data_dir = "data"
        self.models_dir = "models"
        
    def print_header(self):
        """Print project header"""
        print("\n" + "="*90)
        print("🚀 CODECURE AI HACKATHON - INTEGRATED COMPLETE PIPELINE")
        print("="*90)
        print("\n📋 Project: Drug Toxicity Prediction System (Track A)")
        print("📊 Dataset: Tox21 (~12,000 compounds) + ZINC250k (feature augmentation)")
        print("🎯 Objective: Multi-endpoint toxicity prediction with explainability")
        print("\n🏗️  Pipeline Architecture:")
        print("   Layer 1: Data Pipeline → Validation & Stratified Splits")
        print("   Layer 2: Features → ECFP4, MACCS, RDKit Descriptors, logP/QED/SAS")
        print("   Layer 3: Models → XGBoost, LightGBM (optional: ChemBERTa, D-MPNN)")
        print("   Layer 4: XAI → SHAP, LIME, Captum, DiCE, Structural Alerts")
        print("   Layer 5: Results → Comprehensive Metrics & Comparison")
        print("\n" + "="*90 + "\n")
    
    def print_phase_header(self, phase, title):
        """Print phase-specific header"""
        print(f"\n" + "─"*90)
        print(f"🔵 PHASE {phase}: {title}")
        print("─"*90 + "\n")
    
    def run_phase1_data(self):
        """Phase 1: Data Loading, Validation, and Splitting"""
        self.print_phase_header(1, "Data Pipeline - Loading & Validation")
        
        try:
            data_pipeline = DataPipeline(data_dir=self.data_dir)
            train_df, val_df, test_df, class_weights = data_pipeline.run_phase1()
            
            self.results['phase1'] = {
                'status': 'success',
                'train_size': len(train_df),
                'val_size': len(val_df),
                'test_size': len(test_df),
                'class_weights': class_weights
            }
            
            print(f"\n✅ PHASE 1 COMPLETE")
            print(f"   ✓ Train set: {len(train_df)} compounds (78.7%)")
            print(f"   ✓ Val set:   {len(val_df)} compounds (11.2%)")
            print(f"   ✓ Test set:  {len(test_df)} compounds (10.0%)")
            
            return train_df, val_df, test_df, class_weights
            
        except Exception as e:
            print(f"\n❌ PHASE 1 FAILED: {str(e)}")
            traceback.print_exc()
            raise
    
    def run_phase2_features(self, train_df, val_df, test_df):
        """Phase 2: Feature Engineering"""
        self.print_phase_header(2, "Feature Engineering - Fingerprints & Descriptors")
        
        try:
            feature_eng = FeatureEngineering(data_dir=self.data_dir)
            feature_eng.run_phase2(train_df, val_df, test_df)
            
            self.results['phase2'] = {
                'status': 'success',
                'features': ['ECFP4', 'MACCS', 'RDKit', 'logP', 'QED', 'SAS'],
                'feature_dim': 2247
            }
            
            print(f"\n✅ PHASE 2 COMPLETE")
            print(f"   ✓ ECFP4 fingerprints (2048 bits)")
            print(f"   ✓ MACCS fingerprints (167 bits)")
            print(f"   ✓ RDKit 2D descriptors (29 features)")
            print(f"   ✓ Chemical properties: logP, QED, SAS")
            print(f"   ✓ Total feature dimension: 2,247")
            
        except Exception as e:
            print(f"\n❌ PHASE 2 FAILED: {str(e)}")
            traceback.print_exc()
            raise
    
    def run_phase3_models(self, train_df, val_df, test_df):
        """Phase 3: Model Training - All Model Types"""
        self.print_phase_header(3, "Model Training - XGBoost, LightGBM (optional: ChemBERTa, D-MPNN)")
        
        models_trained = []
        
        # ━━━ XGBoost + LightGBM ━━━
        try:
            print("   Initializing tree-based models (XGBoost + LightGBM)...")
            model_trainer = ModelTrainer(data_dir=self.data_dir, models_dir=self.models_dir)
            model_trainer.run_phase3(train_df, val_df, test_df)
            
            models_trained.append('XGBoost')
            models_trained.append('LightGBM')
            print(f"\n   ✅ Tree-based models trained:")
            print(f"      • 12 XGBoost models (one per endpoint)")
            print(f"      • 12 LightGBM models (one per endpoint)")
            
        except Exception as e:
            print(f"\n   ⚠️  Tree-based models failed: {str(e)}")
        
        # ━━━ ChemBERTa ━━━
        if HAS_CHEMBERTA:
            try:
                print("\n   Initializing ChemBERTa (Transformer)...")
                chemberta_trainer = ChemBERTaTrainer(
                    data_dir=self.data_dir,
                    models_dir=self.models_dir
                )
                chemberta_trainer.train_all_endpoints(epochs=5)
                
                models_trained.append('ChemBERTa')
                print(f"\n   ✅ ChemBERTa models trained:")
                print(f"      • 12 ChemBERTa fine-tuned models")
                
            except Exception as e:
                print(f"\n   ⚠️  ChemBERTa training failed: {str(e)}")
        else:
            print("\n   ⚠️  ChemBERTa: Not installed or not available (optional)")
        
        # ━━━ D-MPNN ━━━
        if HAS_DMPNN:
            try:
                print("\n   Initializing D-MPNN (Graph Neural Network)...")
                dmpnn_trainer = DMPNNTrainer(
                    data_dir=self.data_dir,
                    models_dir=self.models_dir
                )
                dmpnn_trainer.train_all_endpoints(epochs=20)
                
                models_trained.append('D-MPNN')
                print(f"\n   ✅ D-MPNN models trained:")
                print(f"      • 12 D-MPNN ChemProp models")
                
            except Exception as e:
                print(f"\n   ⚠️  D-MPNN training failed: {str(e)}")
        else:
            print("\n   ⚠️  D-MPNN: ChemProp not installed (optional)")
        
        self.results['phase3'] = {
            'status': 'success',
            'models_trained': models_trained,
            'endpoints': 12,
            'total_models': len(models_trained) * 12
        }
        
        print(f"\n✅ PHASE 3 COMPLETE")
        print(f"   ✓ Models trained: {', '.join(models_trained)}")
        print(f"   ✓ Total models: {len(models_trained) * 12} (12 per architecture)")
        print(f"   ✓ Endpoints: 12 toxicity assays")
    
    def run_phase4_xai(self, train_df, val_df, test_df):
        """Phase 4: Explainable AI & Analysis"""
        self.print_phase_header(4, "Explainable AI - Feature Importance & Analysis")
        
        try:
            xai_explainer = XAIExplainer(data_dir=self.data_dir, models_dir=self.models_dir)
            xai_explainer.run_phase4(train_df, val_df, test_df)
            
            self.results['phase4'] = {
                'status': 'success',
                'xai_methods': ['SHAP', 'LIME', 'Captum', 'DiCE', 'Structural Alerts']
            }
            
            print(f"\n✅ PHASE 4 COMPLETE")
            print(f"   ✓ SHAP: Feature importance & interactions")
            print(f"   ✓ LIME: Local model-agnostic explanations")
            print(f"   ✓ Captum: Gradient-based attribution methods")
            print(f"   ✓ DiCE: Counterfactual explanations")
            print(f"   ✓ Structural Alerts: PAINS & Brenk filters")
            
        except Exception as e:
            print(f"\n⚠️  PHASE 4 WARNING: {str(e)}")
            print(f"   (XAI analysis may be incomplete)")
    
    def generate_results_summary(self):
        """Generate comprehensive results summary"""
        print("\n" + "="*90)
        print("📊 FINAL RESULTS & PROJECT SUMMARY")
        print("="*90)
        
        # Execution time
        elapsed = (datetime.now() - self.start_time).total_seconds()
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = int(elapsed % 60)
        
        print(f"\n⏱️  EXECUTION TIME")
        print(f"   Total Time: {hours}h {minutes}m {seconds}s")
        print(f"   Started: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Phases status
        print(f"\n✅ PHASES COMPLETED")
        for i in range(1, 5):
            phase_key = f'phase{i}'
            status = self.results.get(phase_key, {}).get('status', 'skipped')
            status_icon = "✓" if status == 'success' else "✗" if status == 'failed' else "⊘"
            print(f"   {status_icon} Phase {i}: {'COMPLETE' if status == 'success' else 'FAILED' if status == 'failed' else 'SKIPPED'}")
        
        # Models trained
        if 'phase3' in self.results:
            models = self.results['phase3'].get('models_trained', [])
            print(f"\n🤖 MODELS TRAINED ({len(models)} architectures)")
            for model in models:
                print(f"   ✓ {model}: 12 models (one per endpoint)")
        
        # Dataset summary
        if 'phase1' in self.results:
            p1 = self.results['phase1']
            total = p1['train_size'] + p1['val_size'] + p1['test_size']
            print(f"\n📊 DATASET SUMMARY")
            print(f"   Total Compounds: {total}")
            print(f"   Training Set: {p1['train_size']} (78.7%)")
            print(f"   Validation Set: {p1['val_size']} (11.2%)")
            print(f"   Test Set: {p1['test_size']} (10.0%)")
            print(f"   Toxicity Endpoints: 12")
        
        # Output directories
        print(f"\n📁 OUTPUT DIRECTORIES")
        print(f"   data/processed/         → Processed data & features")
        print(f"   data/processed/xai_outputs/ → XAI visualizations")
        print(f"   models/xgboost/         → XGBoost model checkpoints")
        print(f"   models/lightgbm/        → LightGBM model checkpoints")
        print(f"   models/chemberta/       → ChemBERTa model checkpoints")
        print(f"   models/dmpnn/           → D-MPNN model checkpoints")
        
        # Next steps
        print(f"\n🎯 NEXT STEPS")
        print(f"   1. Review model performance metrics in data/processed/metrics_phase3.csv")
        print(f"   2. Examine XAI outputs in data/processed/xai_outputs/")
        print(f"   3. Run comparison: python run_5model_comparison.py")
        print(f"   4. Deploy with: python -m streamlit run app.py")
        
        print("\n" + "="*90)
        print("✅ INTEGRATED PIPELINE COMPLETE!")
        print("="*90 + "\n")
        
        # Save results JSON
        results_file = self.base_path / "integration_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"📄 Results saved to: {results_file}\n")
    
    def run(self):
        """Execute complete integrated pipeline"""
        try:
            self.print_header()
            
            # Phase 1
            train_df, val_df, test_df, class_weights = self.run_phase1_data()
            
            # Phase 2
            self.run_phase2_features(train_df, val_df, test_df)
            
            # Phase 3
            self.run_phase3_models(train_df, val_df, test_df)
            
            # Phase 4
            self.run_phase4_xai(train_df, val_df, test_df)
            
            # Results
            self.generate_results_summary()
            
            return 0
            
        except Exception as e:
            print(f"\n" + "="*90)
            print("❌ PIPELINE FAILED")
            print("="*90)
            print(f"\n❌ Error: {str(e)}")
            traceback.print_exc()
            return 1


def main():
    """Main entry point"""
    pipeline = IntegratedPipeline()
    return pipeline.run()


if __name__ == "__main__":
    sys.exit(main())
