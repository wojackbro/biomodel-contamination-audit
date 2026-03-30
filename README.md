# Biomodel Contamination Audit

**Systematic data contamination auditing for biological foundation models**

Protein and RNA language models (ESM-2, ProGen2, ProtTrans, RNA-FM, etc.) increasingly guide wet-lab decisions, drug design, and clinical pipelines. Yet unlike the NLP community — where benchmark contamination is now actively scrutinized — the computational biology space lacks rigorous tools for detecting train/test leakage.

Bio-sequence models have a unique contamination surface: homologous sequences, structural similarity without sequence identity, and fuzzy boundaries between "seen" and "unseen" in evolutionary sequence space. Standard n-gram overlap checks are insufficient. This project implements contamination detection methods that respect biological reality.

## What This Does

1. **Multi-level contamination detection** — exact match, sequence identity (MMseqs2/CD-HIT), structural similarity (TM-score/Foldseek), and embedding-space proximity
2. **Homology-aware split validation** — checks whether train/test splits respect evolutionary relationships at configurable identity thresholds
3. **Benchmark decontamination** — removes leaked sequences and re-evaluates model performance on clean test sets
4. **Model ranking analysis** — quantifies whether contamination inflates benchmarks and whether model rankings change post-audit

## Target Models

| Model | Domain | Training Data |
|-------|--------|---------------|
| ESM-2 (Meta) | Protein | UniRef50/90 |
| ESM-1b | Protein | UniRef50 |
| ProGen2 (Salesforce) | Protein | UniRef90, BFD |
| ProtTrans (ProtT5, ProtBERT) | Protein | UniRef50, BFD |
| RNA-FM | RNA | RNAcentral |
| DNABERT-2 | DNA | Multi-species genomes |

## Target Benchmarks

| Benchmark | Task | Domain |
|-----------|------|--------|
| TAPE | Fluorescence, Stability, Remote Homology, SS, Contact | Protein |
| FLIP | Fitness Landscape Inference | Protein |
| CASP14/15 | Structure Prediction | Protein |
| ProteinGym | Variant Effect Prediction | Protein |
| bpRNA | Secondary Structure | RNA |

## Project Structure

```
├── src/
│   ├── contamination/      # Detection methods
│   ├── benchmarks/          # Benchmark loaders and metadata
│   ├── models/              # Model training data resolvers
│   ├── splits/              # Homology-aware split validation
│   ├── analysis/            # Post-audit analysis and figures
│   └── utils/               # Shared utilities
├── configs/                 # Model/benchmark/pipeline configs
├── data/                    # Raw, processed, and result data
├── notebooks/               # Exploratory analysis
├── scripts/                 # CLI entry points
└── tests/                   # Unit and integration tests
```

## Quick Start

```bash
pip install -e ".[dev]"

# Run contamination audit for ESM-2 against TAPE
python scripts/run_audit.py --model esm2 --benchmark tape --config configs/default_audit.yaml

# Run all audits
python scripts/run_audit.py --config configs/full_audit.yaml
```

## Installation

```bash
# Core dependencies
pip install -e .

# With development tools
pip install -e ".[dev]"

# External tools (for structural contamination detection)
# MMseqs2: https://github.com/soedinglab/MMseqs2
# Foldseek: https://github.com/steineggerlab/foldseek
```
