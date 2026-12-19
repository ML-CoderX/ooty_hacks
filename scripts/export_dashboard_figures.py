"""Export the Biodiscover review figures from the checkout root."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    entry = Path(__file__).resolve().parents[1] / "biodiscover" / "scripts" / "export_dashboard_figures.py"
    run_path(str(entry), run_name="__main__")
