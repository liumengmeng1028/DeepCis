"""Exercise feature scaling and Hi-C SVD with synthetic data in a temporary directory."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from make_split import split

ROOT = Path(__file__).resolve().parents[1]


def run(folder, script, *args):
    subprocess.run([sys.executable, str(ROOT / "dataprocessing" / script), *args],
                   cwd=folder, check=True)


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        config = split()
        config.update( training_cell_lines=["A"], unseen_cell_lines=["B"],train_chromosomes=["chr1"], unseen_test_chromosomes=["chr6"])
        (folder / "split.local.json").write_text(json.dumps(config), encoding="utf-8")
        for cell, chrom, scale in [("A", "chr1", 1), ("A", "chr16", 2),
                                   ("A", "chr6", 3), ("B", "chr6", 4)]:
            dest = folder / "inputs" / "output" / cell / "merged"
            dest.mkdir(parents=True, exist_ok=True)
            table = pd.DataFrame({f"signal{i}": [0.0, 0.5, float(scale)] for i in range(16)})
            table.to_csv(dest / f"merged_{chrom}_signals.csv", index=False)
        run(folder, "c3_log_norm_1.py")
        run(folder, "c3_log_norm_1.py", "--phase", "final_test")
        root = folder / "work" / "preprocessing"
        scaler = json.loads((root / "scaler.json").read_text(encoding="utf-8"))
        assert scaler["fitting_chromosomes"] == ["chr1"] and scaler["fitting_cell_lines"] == ["A"]
        assert np.isclose(scaler["train_max"]["signal0"], np.log(2))
        result = pd.read_csv(root / "normalized" / "B" / "chr6_chip_features_normalized.csv")
        np.testing.assert_allclose(result.signal0, [0, np.log1p(0.5) / np.log(2), 1], atol=1e-6)
        source = folder / "matrices" / "A"
        source.mkdir(parents=True)
        np.savez(source / "chr1_cCRE_matrix.npz", new_matrix=np.diag([1., 2., 3., 4.]))
        run(folder, "d4_hic_norm.py", "--input-root", "matrices", "--output-root", "work/hic",
            "--reduce-dims", "2")
        features = pd.read_csv(folder / "work/hic/A/chr1_cCRE_matrix_2d.csv")
        assert features.shape == (4, 2) and np.isfinite(features.to_numpy()).all()
    print("Synthetic preprocessing checks passed.")


if __name__ == "__main__":
    main()
