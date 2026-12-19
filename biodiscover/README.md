# Biodiscover

Mission 02 starter project. The stub produces repeatable synthetic data and artifacts while the two implementation tracks proceed.

## Quick start

Use Python 3.11 in a virtual environment from this directory.

```bash
python -m pip install -r requirements.txt
python -m src.pipeline --stub
python -m pytest tests/
python -m streamlit run dashboard/app.py
```

In Bash, `bash run_all.sh --stub --skip-embed` runs the same stages without writing fixture embeddings. To run one stage, pass `--stage` with its name. Each stage reads the preceding artifacts from disk. Use the same mode for producers and consumers.

## Team handoff

| Track | Start here |
| --- | --- |
| Ingestion and recognition | Register an adapter in `src/ingest/`. Implement the embedding, classifier, novelty, and fusion interfaces using the Parquet manifest and configured cache. |
| Discovery and presentation | Use the stub outputs to build ecology, clustering, explanations, evaluation, class promotion, and the dashboard. |

The pipeline runs ingest, embed, train, predict, cluster, explain, and evaluate in that order. The real stages expose documented interfaces and raise `NotImplementedError` until implemented. Use `--dataset NAME` to select a registered adapter for real ingestion, and `--holdout-species N` to withhold species at ingest time.

## Stub artifacts

- `data/manifest.parquet` contains synthetic audio and image rows with relative media paths. Its schema metadata includes `stub=true`.
- `outputs/predictions.json` and `outputs/clusters.json` contain a top-level `stub` flag and arrays under `predictions` and `clusters`. The prediction CSV includes a `stub` column and JSON-encoded nested values.
- `outputs/metrics.json` includes fixture counts and null performance metrics. Run the evaluation stage to regenerate it.
- Generated media, caches, and outputs are ignored by Git. Both teammates can generate them locally using the configured seed.

## Data layer

```bash
python scripts/download_data.py
python -m src.ingest.build --dataset demo
python -m pytest tests/
```

The downloader requests **individual** BirdCLEF competition media from Kaggle. It selects up to the configured number of species, 40 clips per species and 200 unlabeled soundscapes. It prefers labels in `data/species_map.csv` and writes the complete provider metadata alongside the selected training index. On missing credentials or rules acceptance it prints the setup steps and exits successfully after recording `setup_required`. Use `--audio-dir PATH` for species-named subfolders, optionally including `unlabeled_soundscapes/`. To download only the public sources, use `--sources esc50 ena24`.

The ESC-50 downloader retains `meta/esc50.csv` and the provider license, extracting only the allowlisted noise categories from the archive. The ENA24 downloader reads the public annotation index and requests at most 60 individual images per available class, up to 24 classes. It keeps single-label images, uses published camera sequence IDs when available, and preserves only explicitly labeled empty frames as image noise. The current public index has 22 categories with available metadata. Source and license details are recorded in `data/raw/DOWNLOAD_REPORT.json`. [BirdCLEF 2024](https://www.kaggle.com/competitions/birdclef-2024/data) · [ESC-50 license](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) · [ENA24](https://lila.science/datasets/ena24detection)

The `demo` build uses the available downloaded sources. With no local demo data it generates a separate acceptance fixture containing intentional byte duplicates, missing metadata and one zero-length file. Use `--fixture` to force that mode or `--require-real` to require downloaded media. The manifest parquet metadata and audit mark fixture runs. Native adapter builds are available via `--dataset birdclef`, `--dataset esc50`, and `--dataset camera_trap`.

`data/species_map.csv` defines **synthetic classes**. The source observations come from different continents. Bird-to-bird matches use related taxa where possible. The remaining draft mappings are marked `mixed`, with `cross_taxon_demo_mapping` on the output records. These pairing exercises provide no evidence that the source labels identify the same species. Synthetic locations have no coordinates, and their contextual fields are flagged. When both modalities are available, the build balances the sampled pools for approximately 70/15/15 labeled events and retains surplus media in the unlabeled split. With only one modality available, events use that modality.

Set `holdout_species` in `config.yaml` to a list of demo class names. An entire held-out class goes to test, and the event IDs are written to `outputs/holdout.json`. The cleaner records missing values before the pairing stage assigns synthetic metadata. It drops exact duplicates, flags duplicate audio prefixes with matching duration, quarantines corrupt media and secondary near-duplicates in the unlabeled split, and uses `data/site_metadata.csv` for optional habitat and altitude fill. The optional site CSV takes `site_id,habitat,altitude_m`. The full audit is in `outputs/data_audit.json`.
