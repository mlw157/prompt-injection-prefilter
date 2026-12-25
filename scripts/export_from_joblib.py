"""Convert a trained scikit-learn joblib checkpoint into pickle-free model files
(config.json, vocab.json, weights.npz).

Usage:
  python scripts/export_from_joblib.py --joblib path/to/model.joblib --out ./model
"""

import argparse
from pathlib import Path
import joblib
import numpy as np

from pi_prefilter.model import PIPrefilter, THRESHOLD_PRESETS


def export_joblib(src_joblib: Path, out_dir: Path) -> Path:
    old = joblib.load(src_joblib)

    inst = PIPrefilter(
        max_features=old.max_features,
        weights=old.weights,
        span_blend=old.span_blend,
        min_len_split=old.min_len_split,
        max_spans=old.max_spans,
    )
    inst.word_vec_ = old.word_vec_
    inst.meta_mean_ = old.meta_scaler_.mean_.astype(np.float64)
    inst.meta_scale_ = old.meta_scaler_.scale_.astype(np.float64)
    inst.w_ = old.w_.astype(np.float64)
    inst.compact_ = PIPrefilter._extract_compact_weights(old.models_)
    inst.thresholds_ = dict(THRESHOLD_PRESETS)
    inst.classes_ = np.array([0, 1])

    inst.save_pretrained(out_dir)
    total_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024)
    print(f"Saved pickle-free model to {out_dir} ({total_mb:.2f} MB total)")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Export joblib model to pickle-free format.")
    parser.add_argument("--joblib", required=True, type=Path, help="Path to trained joblib file.")
    parser.add_argument("--out", default=Path("model"), type=Path, help="Output directory.")
    args = parser.parse_args()
    export_joblib(args.joblib, args.out)


if __name__ == "__main__":
    main()
