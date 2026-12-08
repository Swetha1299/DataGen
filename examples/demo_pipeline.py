"""SynthForge end-to-end demo using the Python API.

Usage:
    python examples/demo_pipeline.py

Downloads the UCI Adult Income dataset (if not cached), runs the full
generation pipeline with DP-SGD (epsilon=10), and prints the quality report.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/adult_income.parquet")


def load_or_download() -> pd.DataFrame:
    if DATA_PATH.exists():
        print(f"Loading cached dataset from {DATA_PATH}")
        df = pd.read_parquet(DATA_PATH)
    else:
        print("Downloading UCI Adult Income from UCI ML Repository...")
        from ucimlrepo import fetch_ucirepo
        adult = fetch_ucirepo(id=2)
        df = pd.concat([adult.data.features, adult.data.targets], axis=1)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_parquet(DATA_PATH, index=False)
        print(f"Saved to {DATA_PATH}")

    # Normalise label encoding (OpenML v2 adds trailing periods in test split)
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip().str.rstrip(".")

    print(f"Dataset: {len(df):,} rows, {len(df.columns)} columns")
    return df


def main() -> None:
    from synthforge.core.config import GenerationConfig, PrivacyConfig
    from synthforge.pipeline.runner import PipelineRunner

    df = load_or_download()

    # Split: 80% train, 20% test (for TSTR utility scoring)
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)

    config = GenerationConfig(
        generator="tvae",
        n_samples=5000,
        seed=42,
        privacy=PrivacyConfig(
            mechanism="dp_sgd",
            epsilon=10.0,
            max_grad_norm=1.0,
        ),
    )

    output_dir = Path("output/adult_income_demo")
    print(f"\nRunning pipeline → {output_dir}")
    print(f"  Training rows:  {len(train_df):,}")
    print(f"  Generating:     {config.n_samples:,} synthetic rows")
    print(f"  DP budget:      epsilon={config.privacy.epsilon}")

    runner = PipelineRunner(llm_provider="auto")
    package = runner.run(
        data=train_df,
        config=config,
        output_dir=output_dir,
        real_test=test_df,
        target_column="income",
    )

    qr = package.quality_report
    print("\n--- Quality Report ---")
    print(f"  Run ID:         {package.run_id[:16]}...")
    print(f"  Rows generated: {len(package.synthetic_data):,}")
    print(f"  Epsilon spent:  {package.metadata.get('epsilon_spent', 'N/A'):.4f}")
    print(f"  Fidelity:       {qr.fidelity.overall_score:.3f}  (pass={qr.fidelity.passed})")
    det = qr.privacy_risk
    print(f"  Detection AUC:  {det.detection_auc:.3f}  (pass={det.detection_passed})")
    print(f"  Privacy DCR p5: {qr.privacy_risk.dcr_p5:.4f}  (pass={qr.privacy_risk.dcr_passed})")
    if qr.utility:
        print(f"  TSTR AUC:       {qr.utility.tstr_auc:.3f}")
        print(f"  TRTR AUC:       {qr.utility.trtr_auc:.3f}")
        print(f"  TSTR/TRTR:      {qr.utility.ratio:.3f}  (pass={qr.utility.passed})")
    print(f"\n  Overall: {qr.overall_score:.3f}  ({'PASS' if qr.pass_fail else 'FAIL'})")
    print(f"\nOutput written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
