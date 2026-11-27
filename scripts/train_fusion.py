"""Train an EEG + face fusion model with leave-one-subject-out cross-validation.

Run the two baselines first (scripts/train_baseline.py); fusion starts each
branch from the baseline trained on the same fold, and late fusion reuses
them directly.

    .venv\\Scripts\\python.exe scripts\\train_fusion.py --strategy late      # minutes
    .venv\\Scripts\\python.exe scripts\\train_fusion.py --strategy early
    .venv\\Scripts\\python.exe scripts\\train_fusion.py --strategy hybrid
    .venv\\Scripts\\python.exe scripts\\train_fusion.py --strategy early --size large   # best model

``--size large`` is early fusion with wider branches (sizes in the
``large_early_fusion`` section of configs/default.yaml). Its branches differ
in size from the baselines, so it is trained from scratch at a learning rate
of 1e-3.

Results go to runs/<strategy>_fusion/ (runs/early_fusion_large/ for the large
model). Each finished fold is saved on its own, so an interrupted run resumes
where it stopped, and several processes can split the folds (``--folds 1 2 3
--threads 4``) and share an output folder.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import yaml

from driver_monitoring.data.prepare import load_prepared
from driver_monitoring.training.data import branch_kwargs, build_inputs
from driver_monitoring.training.late_fusion import run_late_fusion
from driver_monitoring.training.loso import TrainConfig, run_loso

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=["early", "late", "hybrid"], required=True)
    ap.add_argument("--size", choices=["default", "large"], default="default",
                    help="large = wider early fusion, the best model (early only)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    ap.add_argument("--data", type=Path, help="processed data folder (default: from the config)")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs", help="folder for all runs (e.g. on Google Drive)")
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cuda or cpu")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lr", type=float, help="default 5e-4 (branches start pre-trained), 1e-3 for --size large")
    ap.add_argument("--modality-dropout", type=float, default=0.15)
    ap.add_argument("--no-init", action="store_true", help="train branches from scratch")
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    large = args.size == "large"
    if large and args.strategy != "early":
        ap.error("--size large is only defined for early fusion")

    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(args.config.read_text())
    processed = args.data or ROOT / cfg["data"]["processed"]
    inputs = build_inputs(load_prepared(processed / "drozy", processed / "drozy_face"))
    eeg_kw, face_kw = branch_kwargs(inputs)
    runs = args.runs
    out = args.out or runs / (f"{args.strategy}_fusion" + ("_large" if large else ""))

    if args.strategy == "late":
        summary = run_late_fusion(inputs, runs / "eeg_baseline", runs / "face_baseline", out,
                                  eeg_kw, face_kw, folds=args.folds)
    else:
        kwargs = {"eeg_kwargs": eeg_kw, "face_kwargs": face_kw, "modality_dropout": args.modality_dropout}
        if large:
            size = cfg["large_early_fusion"]
            kwargs = {"eeg_kwargs": {**eeg_kw, **size["eeg"]}, "face_kwargs": {**face_kw, **size["face"]},
                      "hidden": size["hidden"], "modality_dropout": args.modality_dropout}
        no_init = args.no_init or large
        tc = TrainConfig(model=args.strategy, epochs=args.epochs, patience=args.patience,
                         lr=args.lr or (1e-3 if large else 5e-4), seed=cfg["seed"], model_kwargs=kwargs,
                         device=args.device,
                         init_from={} if no_init else {"eeg": str(runs / "eeg_baseline"),
                                                       "face": str(runs / "face_baseline")})
        summary = run_loso(tc, inputs, out, args.folds)

    print("\nPooled over all test windows:")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                      for k, v in summary["pooled"].items()}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
