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
