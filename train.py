"""Train the final Tri-ChAM classifier."""

import argparse
from pathlib import Path

import torch
from src.data import DATA_DIRECTORY
from src.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIRECTORY / "dynamic.csv")
    parser.add_argument("--output", type=Path, default=Path("model.pt"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--esm", type=Path, help="Optional local ESM model file")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train(args.data, args.output, args.device, args.esm)


if __name__ == "__main__":
    main()
