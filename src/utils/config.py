"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    family: str
    source: str
    training_data: dict[str, Any]
    paper: str = ""


@dataclass
class BenchmarkConfig:
    name: str
    domain: str
    task_type: str
    source: str
    split_method: str
    url: str = ""
    cutoff_date: str | None = None
    num_test_sequences: int | None = None


@dataclass
class ContaminationMethodConfig:
    enabled: bool = True
    thresholds: list[float] = field(default_factory=list)
    tool: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditConfig:
    name: str
    output_dir: Path
    random_seed: int
    models: dict[str, ModelConfig]
    benchmarks: dict[str, BenchmarkConfig]
    detection_methods: dict[str, ContaminationMethodConfig]
    identity_thresholds: list[float]
    clustering_tool: str = "mmseqs2"
    check_temporal_leakage: bool = True


def load_config(path: str | Path) -> AuditConfig:
    """Load and parse a YAML audit configuration file."""
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f)

    models = {}
    for key, m in raw.get("models", {}).items():
        models[key] = ModelConfig(
            name=m["name"],
            family=m["family"],
            source=m["source"],
            training_data=m.get("training_data", {}),
            paper=m.get("paper", ""),
        )

    benchmarks = {}
    for key, b in raw.get("benchmarks", {}).items():
        benchmarks[key] = BenchmarkConfig(
            name=b["name"],
            domain=b["domain"],
            task_type=b["task_type"],
            source=b["source"],
            split_method=b["split_method"],
            url=b.get("url", ""),
            cutoff_date=b.get("cutoff_date"),
            num_test_sequences=b.get("num_test_sequences"),
        )

    detection = raw.get("contamination_detection", {}).get("methods", {})
    detection_methods = {}
    for key, d in detection.items():
        detection_methods[key] = ContaminationMethodConfig(
            enabled=d.get("enabled", True),
            thresholds=d.get("thresholds", d.get("tmscore_thresholds", d.get("k_values", []))),
            tool=d.get("tool", ""),
            extra={k: v for k, v in d.items() if k not in ("enabled", "thresholds", "tool")},
        )

    split_cfg = raw.get("split_validation", {})
    audit_cfg = raw.get("audit", {})

    return AuditConfig(
        name=audit_cfg.get("name", "unnamed_audit"),
        output_dir=Path(audit_cfg.get("output_dir", "data/results")),
        random_seed=audit_cfg.get("random_seed", 42),
        models=models,
        benchmarks=benchmarks,
        detection_methods=detection_methods,
        identity_thresholds=split_cfg.get("identity_thresholds", [0.3]),
        clustering_tool=split_cfg.get("clustering_tool", "mmseqs2"),
        check_temporal_leakage=split_cfg.get("check_temporal_leakage", True),
    )
