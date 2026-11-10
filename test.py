"""Evaluate Tri-ChAM or predict probabilities for a new molecular table."""

import argparse
from pathlib import Path

import torch
from src.data import DATA_DIRECTORY
from src.inference import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIRECTORY / "dynamic.csv")
    parser.add_argument("--checkpoint", type=Path, default=Path("model.pt"))
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--esm", type=Path, help="Optional local ESM model file")
    args = parser.parse_args()
    if args.output.resolve() in {args.data.resolve(), args.checkpoint.resolve()}:
        raise ValueError(
            "Prediction output must differ from the input data and checkpoint"
        )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result, metrics = predict(args.data, args.checkpoint, args.device, args.esm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    print(f"Saved {len(result)} predictions to {args.output.name}")


if __name__ == "__main__":
    main()
