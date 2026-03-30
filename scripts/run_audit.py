#!/usr/bin/env python3
"""Main CLI entry point for running contamination audits.

Usage:
    python scripts/run_audit.py --config configs/default_audit.yaml
    python scripts/run_audit.py --model esm2 --benchmark tape_fluorescence
    python scripts/run_audit.py --demo  # Run with synthetic data
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.contamination.pipeline import ContaminationAuditPipeline
from src.analysis.visualize import generate_full_report
from src.utils.config import load_config
from src.utils.sequence_io import BioSequence

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(
    n_test: int = 50,
    n_train: int = 200,
    n_contaminated: int = 10,
    seq_length: int = 100,
    seed: int = 42,
) -> tuple[list[BioSequence], list[BioSequence]]:
    """Generate synthetic protein sequences for demonstration.

    Creates a test set where `n_contaminated` sequences are exact copies from
    training, and the rest are random. Also includes near-homologs (sequences
    with high but <100% identity) to test graded detection.
    """
    import random

    random.seed(seed)
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"

    def random_seq(length: int) -> str:
        return "".join(random.choices(amino_acids, k=length))

    def mutate_seq(seq: str, mutation_rate: float) -> str:
        return "".join(
            random.choice(amino_acids) if random.random() < mutation_rate else c
            for c in seq
        )

    train_sequences = [
        BioSequence(id=f"train_{i:04d}", sequence=random_seq(seq_length), source="synthetic_train")
        for i in range(n_train)
    ]

    test_sequences = []

    for i in range(n_contaminated):
        donor = train_sequences[i]
        test_sequences.append(
            BioSequence(
                id=f"test_exact_{i:04d}",
                sequence=donor.sequence,
                source="synthetic_test",
                metadata={"contamination_type": "exact", "donor_id": donor.id},
            )
        )

    n_near_homologs = min(n_contaminated, n_test - n_contaminated)
    for i in range(n_near_homologs):
        donor = train_sequences[n_contaminated + i]
        mutated = mutate_seq(donor.sequence, mutation_rate=0.1)
        test_sequences.append(
            BioSequence(
                id=f"test_homolog_{i:04d}",
                sequence=mutated,
                source="synthetic_test",
                metadata={"contamination_type": "near_homolog", "donor_id": donor.id},
            )
        )

    n_clean = n_test - len(test_sequences)
    for i in range(n_clean):
        test_sequences.append(
            BioSequence(
                id=f"test_clean_{i:04d}",
                sequence=random_seq(seq_length),
                source="synthetic_test",
                metadata={"contamination_type": "clean"},
            )
        )

    random.shuffle(test_sequences)
    return test_sequences, train_sequences


def run_demo() -> None:
    """Run a demonstration audit with synthetic data."""
    logger.info("Running demonstration audit with synthetic data...")

    config = load_config("configs/default_audit.yaml")

    config.detection_methods = {
        k: v
        for k, v in config.detection_methods.items()
        if k in ("exact_match", "ngram_overlap")
    }

    pipeline = ContaminationAuditPipeline(config)

    test_seqs, train_seqs = generate_synthetic_data(
        n_test=50, n_train=200, n_contaminated=10
    )

    logger.info("Generated %d test and %d train synthetic sequences", len(test_seqs), len(train_seqs))

    result = pipeline.audit_pair("esm2", "tape_fluorescence", test_seqs, train_seqs)

    print("\n" + "=" * 70)
    print("CONTAMINATION AUDIT RESULTS (DEMO)")
    print("=" * 70)

    for report in result.contamination_reports:
        summary = report.summary()
        print(
            f"\n  {summary['method']} (threshold={summary['threshold']}):"
            f"\n    Contaminated: {summary['contaminated']}/{summary['total_test']}"
            f" ({summary['contamination_rate']:.1%})"
        )

    for sv in result.split_validations:
        summary = sv.summary()
        print(
            f"\n  Split validation (identity={summary['identity_threshold']:.0%}):"
            f"\n    Leaked: {summary['leaked_test']}/{summary['total_test']}"
            f" ({summary['leakage_rate']:.1%})"
        )

    output_dir = Path("data/results/demo")
    pipeline.results = [result]
    pipeline.save_results(output_dir)

    summary_df = pipeline.get_summary_dataframe()
    if not summary_df.empty:
        generate_full_report(summary_df, output_dir / "figures")

    print(f"\n  Results saved to: {output_dir}")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run contamination audit on bio-foundation models",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_audit.yaml",
        help="Path to audit configuration YAML",
    )
    parser.add_argument("--model", type=str, help="Specific model to audit")
    parser.add_argument("--benchmark", type=str, help="Specific benchmark to audit")
    parser.add_argument("--demo", action="store_true", help="Run demo with synthetic data")
    parser.add_argument("--output-dir", type=str, help="Override output directory")

    args = parser.parse_args()

    if args.demo:
        run_demo()
        return

    config = load_config(args.config)

    if args.output_dir:
        config.output_dir = Path(args.output_dir)

    pipeline = ContaminationAuditPipeline(config)

    from src.benchmarks.loader import BENCHMARK_LOADERS, TAPELoader, GenericFastaLoader
    from src.models.training_data import TrainingDataResolver

    resolver = TrainingDataResolver()
    pairs = []

    target_models = [args.model] if args.model else list(config.models.keys())
    target_benchmarks = [args.benchmark] if args.benchmark else list(config.benchmarks.keys())

    for model_key in target_models:
        model_cfg = config.models.get(model_key)
        if not model_cfg:
            logger.warning("Model '%s' not found in config", model_key)
            continue

        source = resolver.resolve(model_key, model_cfg.training_data)
        train_seqs = resolver.load_training_sequences(source, max_sequences=50000)

        if not train_seqs:
            logger.warning(
                "No training data found for %s. "
                "Download data first with scripts/download_data.py",
                model_key,
            )
            continue

        for bench_key in target_benchmarks:
            bench_cfg = config.benchmarks.get(bench_key)
            if not bench_cfg:
                continue

            if bench_cfg.domain != model_cfg.family:
                continue

            loader_cls = BENCHMARK_LOADERS.get(bench_cfg.source, GenericFastaLoader)
            if bench_cfg.source == "tape":
                task = bench_key.replace("tape_", "")
                loader = TAPELoader(task=task)
            else:
                loader = loader_cls()

            test_seqs = loader.load_test_sequences()
            if not test_seqs:
                logger.warning("No test sequences found for %s", bench_key)
                continue

            pairs.append((model_key, bench_key, test_seqs, train_seqs))

    if not pairs:
        logger.error(
            "No valid (model, benchmark) pairs found. "
            "Run with --demo for a demonstration, or download benchmark data first."
        )
        return

    results = pipeline.run_full_audit(pairs)
    pipeline.save_results()

    summary_df = pipeline.get_summary_dataframe()
    generate_full_report(summary_df, config.output_dir / "figures")

    logger.info("Audit complete. Results in %s", config.output_dir)


if __name__ == "__main__":
    main()
