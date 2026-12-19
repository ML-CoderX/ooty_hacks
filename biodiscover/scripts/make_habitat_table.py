"""Generate editable ecological profiles from the demo species mapping."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import get_config
from src.ecology import HABITAT_COLUMNS, habitat_name
from src.ingest.common import write_csv
from src.ingest.pairing import load_species_map
from src.logging_utils import configure_logging, get_logger

LOG = get_logger(__name__)
REGIONAL_HABITATS = "shola forest|grassland|plantation|riparian|scrub"


def build_template(mapping_path: Path, output: Path, *, overwrite: bool = False) -> Path:
    """Write an illustrative template while preserving manually edited files by default."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Choose a different --output or pass --overwrite.")
    records = [{
        "demo_species": row.demo_species,
        "habitats": "|".join(dict.fromkeys(filter(None, (habitat_name(row.habitat_hint),
                         "plantation" if row.demo_species.endswith("-edge") else None)))) or REGIONAL_HABITATS,
        "altitude_min_m": 300, "altitude_max_m": 2700,
        "active_seasons": "winter|pre-monsoon|monsoon|post-monsoon",
        "nocturnal": "",
        "notes": "Illustrative Nilgiris demo template. Verify species ranges and diel activity before field use.",
    } for row in load_species_map(mapping_path)]
    write_csv(output, pd.DataFrame(records, columns=HABITAT_COLUMNS))
    return output


def main() -> None:
    """Write the editable template to the configured data directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    config = get_config()
    parser.add_argument("--species-map", type=Path, default=config.paths.data / "species_map.csv")
    parser.add_argument("--output", type=Path, default=config.paths.data / "habitat_table.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_logging()
    LOG.info("Wrote %s", build_template(args.species_map, args.output, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
