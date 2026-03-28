"""
🚀 CodeCure Complete Project Runner
====================================
Single entry point for running the entire integrated pipeline.

Usage:
    python start.py          # Run complete pipeline
    python start.py --help   # Show options
"""

import sys
import subprocess
from pathlib import Path

def main():
    """Run integrated pipeline"""
    script = Path(__file__).parent / "run_integrated_complete_pipeline.py"
    
    if not script.exists():
        print(f"❌ Error: {script} not found!")
        return 1
    
    print("\n" + "="*90)
    print("🚀 CodeCure - Starting Integrated Complete Pipeline")
    print("="*90)
    print("\n📋 This will execute:")
    print("   Phase 1: Data Loading & Validation")
    print("   Phase 2: Feature Engineering")
    print("   Phase 3: Model Training (XGBoost, LightGBM, ChemBERTa, D-MPNN)")
    print("   Phase 4: Explainable AI & Results")
    print("\n⏱️  Estimated time: 15-30 minutes (depends on your system)")
    print("="*90 + "\n")
    
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=Path(__file__).parent
        )
        return result.returncode
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Error running pipeline: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
