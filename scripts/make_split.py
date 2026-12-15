"""Write an editable local parameter file for the two preprocessing programs."""
import json
from pathlib import Path


def split():
    return {
        "training_cell_lines": ["GM12878", "HepG2", "K562", "HeLaS3"],
        "unseen_cell_lines": ["HCT116"],
        "train_chromosomes": [f"chr{i}" for i in range(1, 23) if i not in (6, 16)],
        "validation_chromosomes": ["chr16"],
        "test_chromosomes": ["chr6"],
        "data": {
            "raw_cell_root": "inputs/output",
            "raw_feature_subdir": "merged",
            "raw_feature_pattern": "merged_{chromosome}_signals.csv",
            "normalized_feature_root": "normalized",
        },
        "outputs": {
            "root": "work/preprocessing",
            "feature_scalers": "scaler.json",
            "preprocessing_audit": "audit.csv",
        },
    }


if __name__ == "__main__":
    path = Path("split.local.json")
    with path.open("x", encoding="utf-8") as handle:
        print(json.dumps(split(), indent=2), file=handle)
    print(f"Created {path}. Review paths and cell lines before running preprocessing.")
