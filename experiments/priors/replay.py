"""Recover training masks from the frozen development study."""

from full119 import replay
from survey import OUT

if __name__ == "__main__":
    replay(OUT / "train_full119", "train")
