"""Run the Biodiscover grading evaluator from the checkout root."""

from pathlib import Path
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "biodiscover"))
    from src.evaluate import main

    main(default_outputs=root / "outputs")
