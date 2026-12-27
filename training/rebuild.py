"""Run the image audit, feature extraction, classifier selection and final evaluation."""
import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from training.dedupe import audit
from training.extract import extract
from training.fit import fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("weights/research"))
    args = parser.parse_args()
    audit(args.data_dir, args.output)
    extract(args.data_dir, args.output)
    with threadpool_limits(limits=4):
        fit(args.output)
