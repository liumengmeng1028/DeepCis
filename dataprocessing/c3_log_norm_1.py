"""P0-1 leakage-safe epigenomic preprocessing.

Fit log1p + min/max only on the four training cell lines and training
chromosomes. Validation/test/unseen files are transform-only. Raw feature CSVs
contain no expression labels. Outputs are isolated under the P0-1 root.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import numpy as np
import pandas as pd

COORD_COLUMNS = ["chrom", "start", "end", "position"]
DROP_COLUMNS = {"ATAC_signal", "range_key"}


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def raw_path(config, cell: str, chrom: str) -> Path:
    data = config["data"]
    return Path(data["raw_cell_root"]) / cell / data["raw_feature_subdir"] / data["raw_feature_pattern"].format(chromosome=chrom)


def discover_features(path: Path) -> List[str]:
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    features = [c for c in columns if c not in COORD_COLUMNS and c not in DROP_COLUMNS]
    if len(features) != 16:
        raise ValueError(f"Expected 16 epigenomic features after dropping ATAC; found {len(features)} in {path}: {features}")
    return features


def iter_log_values(path: Path, features: List[str], chunksize: int):
    for chunk in pd.read_csv(path, usecols=features, chunksize=chunksize):
        values = chunk.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float64)
        yield np.log1p(np.clip(values, 0.0, None))


def fit_scaler(config, chunksize: int):
    cells = config["training_cell_lines"]
    chroms = config["train_chromosomes"]
    first = raw_path(config, cells[0], chroms[0])
    features = discover_features(first)
    mins = np.full(len(features), np.inf, dtype=np.float64)
    maxs = np.full(len(features), -np.inf, dtype=np.float64)
    rows = 0
    files = []
    for cell in cells:
        for chrom in chroms:
            path = raw_path(config, cell, chrom)
            if not path.exists():
                raise FileNotFoundError(path)
            if discover_features(path) != features:
                raise ValueError(f"Feature order differs: {path}")
            for values in iter_log_values(path, features, chunksize):
                mins = np.minimum(mins, np.min(values, axis=0))
                maxs = np.maximum(maxs, np.max(values, axis=0))
                rows += len(values)
            files.append(str(path))
    spans = maxs - mins
    zero_range = spans == 0
    spans[zero_range] = 1.0
    return {
        "protocol": "log1p_then_train_minmax_then_clip_0_1",
        "features": features,
        "train_min": {f: float(v) for f, v in zip(features, mins)},
        "train_max": {f: float(v) for f, v in zip(features, maxs)},
        "range_used": {f: float(v) for f, v in zip(features, spans)},
        "zero_range_features": [f for f, flag in zip(features, zero_range) if flag],
        "fitting_cell_lines": cells,
        "fitting_chromosomes": chroms,
        "fit_rows": rows,
        "fit_files": files,
        "contains_expression_label": False,
        "transform_stats": [],
    }


def phase_targets(config, phase: str):
    if phase == "train_validation":
        return [
            (c, h, "train" if h in config["train_chromosomes"] else "validation")
            for c in config["training_cell_lines"]
            for h in config["train_chromosomes"] + config["validation_chromosomes"]
        ]
    if phase == "final_test":
        targets = [
            (c, h, "final_test")
            for c in config["training_cell_lines"]
            for h in config["test_chromosomes"]
        ]
        unseen_chroms = config.get("unseen_test_chromosomes", [f"chr{i}" for i in range(1, 23)])
        targets.extend(
            (c, h, "unseen_evaluation")
            for c in config["unseen_cell_lines"]
            for h in unseen_chroms
        )
        return targets
    raise ValueError(phase)


def transform_file(source: Path, target: Path, cell: str, chrom: str, split: str, scaler: Dict, chunksize: int, overwrite: bool):
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing overwrite: {target}")
    features = scaler["features"]
    mins = np.array([scaler["train_min"][f] for f in features], dtype=np.float64)
    spans = np.array([scaler["range_used"][f] for f in features], dtype=np.float64)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    below = np.zeros(len(features), dtype=np.int64)
    above = np.zeros(len(features), dtype=np.int64)
    rows = 0
    wrote_header = False
    if discover_features(source) != features:
        raise ValueError(f"Feature order differs: {source}")
    for chunk in pd.read_csv(source, chunksize=chunksize):
        values = chunk[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float64)
        values = np.log1p(np.clip(values, 0.0, None))
        below += np.sum(values < mins, axis=0)
        above += np.sum(values > (mins + spans), axis=0)
        chunk[features] = np.clip((values - mins) / spans, 0.0, 1.0).astype(np.float32)
        chunk = chunk.drop(columns=[c for c in DROP_COLUMNS if c in chunk.columns], errors="ignore")
        chunk.to_csv(tmp, mode="a", header=not wrote_header, index=False)
        wrote_header = True
        rows += len(chunk)
    os.replace(tmp, target)
    stats = []
    for i, feature in enumerate(features):
        count = int(below[i] + above[i])
        stats.append({"source_path": str(source), "output_path": str(target), "cell_line": cell, "chromosome": chrom, "split": split, "feature": feature, "clipping_below_count": int(below[i]), "clipping_above_count": int(above[i]), "clipping_count": count, "clipping_proportion": float(count / max(rows, 1)), "rows": rows, "contains_expression_label": False})
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p0_1_split.json")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--phase", choices=("train_validation", "final_test"), default="train_validation")
    parser.add_argument("--scaler-in", default=None, help="Required for final_test; prevents refitting")
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_json(args.config)
    root = Path(args.output_root) if args.output_root else Path(config["outputs"]["root"])
    if str(root).startswith("/data1/"):
        raise RuntimeError("P0-1 outputs cannot be written under /data1")
    scaler_path = Path(args.scaler_in) if args.scaler_in else root / config["outputs"]["feature_scalers"]
    if args.phase == "final_test":
        if not args.scaler_in and not scaler_path.exists():
            raise RuntimeError("final_test preprocessing requires an existing train-only scaler")
        scaler = load_json(scaler_path)
    else:
        if scaler_path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing overwrite of scaler: {scaler_path}")
        scaler = fit_scaler(config, args.chunksize)
    normalized_root = root / config["data"]["normalized_feature_root"]
    new_stats = []
    access_rows = []
    for cell, chrom, split in phase_targets(config, args.phase):
        source = raw_path(config, cell, chrom)
        if not source.exists():
            raise FileNotFoundError(source)
        target = normalized_root / cell / f"{chrom}_chip_features_normalized.csv"
        new_stats.extend(transform_file(source, target, cell, chrom, split, scaler, args.chunksize, args.overwrite))
        access_rows.append({"path": str(source), "split": split, "cell_line": cell, "chromosome": chrom, "contains_expression_label": False, "purpose": "fit_and_transform" if split == "train" and args.phase == "train_validation" else "transform_only"})
    # Replace same cell/chrom/feature records on explicit overwrite; otherwise append new phase.
    identities = {(r["cell_line"], r["chromosome"], r["feature"]) for r in new_stats}
    prior = [r for r in scaler.get("transform_stats", []) if (r.get("cell_line"), r.get("chromosome"), r.get("feature")) not in identities]
    scaler["transform_stats"] = prior + new_stats
    scaler["transform_chromosomes"] = sorted({r["chromosome"] for r in scaler["transform_stats"]})
    scaler["transform_cell_lines"] = sorted({r["cell_line"] for r in scaler["transform_stats"]})
    save_json(root / config["outputs"]["feature_scalers"], scaler)
    audit_path = root / config["outputs"]["preprocessing_audit"]
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scaler["transform_stats"]).to_csv(audit_path, index=False)
    access_path = root / "reports" / f"preprocessing_{args.phase}_access_log.csv"
    access_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(access_rows).to_csv(access_path, index=False)
    print(json.dumps({"phase": args.phase, "files_transformed": len(access_rows), "fit_rows": scaler.get("fit_rows"), "scaler": str(root / config["outputs"]["feature_scalers"]), "audit": str(audit_path), "normalized_root": str(normalized_root)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

