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
- `outputs/metrics.json` has the grading schema with null performance metrics in stub mode.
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

## Adaption Labs

Place `ADAPTION_API_KEY` in the ignored `.env` file or set it in the process environment. The SDK uses the production API. The doctor checks one dataset listing with an authenticated client. SDK 0.21.0 exposes no standalone credit balance method. [SDK quickstart](https://docs.adaptionlabs.ai/adaptive-data-quickstart/)

```bash
python -m src.adaption_stage --doctor
python -m src.adaption_stage --estimate-only
python -m src.adaption_stage
bash run_all.sh --dataset demo --no-adaption
```

The pipeline runs Adaption between ingestion and embedding. The pilot takes at most 30 rows from `data/adaption/species_seed.csv`, starting with visual questions, and leaves blank seed answers intact. Each request is estimated before launch. The default budget is one credit and is configurable in `config.yaml`. Retries use the same provider idempotency key. A validated matching cache replays without a paid launch. The log records live, cached, and skipped runs and preserves missing provider measurements as nulls. [Estimate and adaptation reference](https://docs.adaptionlabs.ai/api/python/resources/datasets/methods/adapt)

After a genuine export, preserve the Parquet and receipt files under `data/adaption/cache/` with the generated species knowledge and facts files. The export's enhanced answers go to the review queue only when they match a pilot question and include a source URL. Ecological priors are unverified and contribute at most 5% of the score. The original seed file stays editable. `--no-adaption` disables API calls, ecological priors, and text blending.

Build a real-data manifest and use `python -m src.vision` to populate the shared OpenCLIP image cache. Run `python -m src.evaluate --adaption-effect` to compare the same image prototypes and test events with and without Adaption descriptions. The evaluator reports few-shot accuracy for classes with at most five train images and novelty AUROC on held-out species. It excludes the synthetic acceptance fixture and reports null for unsupported measurements.

Image class promotion uses separate reviewed events for the centroid and novelty radius, then queues a provider profile in the background. `python -m src.adapt --process-adaption-queue` resumes unfinished profiles. Downloaded profiles are attached as unverified. The dashboard shows run receipts, the review queue, and the ablation.

## Camera-trap images

```bash
python -m src.vision
python -m src.vision
python -m src.evaluate --vision --degradation
```

Vision reads image rows from `data/manifest.parquet`. The default model is OpenCLIP ViT-B/32 with `laion2b_s34b_b79k`. Set `models.vision: bioclip` to use BioCLIP. A local LAION checkpoint can be supplied through `vision.checkpoint`. Changing the encoder requires a new cache and fitted image head. [OpenCLIP weights](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) · [BioCLIP weights](https://huggingface.co/imageomics/bioclip)

`cache/embeddings/image/<id>.npy` has the 512-D unit full-image vector followed by the arithmetic mean of four 512-D unit tile vectors. The `_views` file holds the full image, centre crop, and top-left, top-right, bottom-left, bottom-right tiles in that order. Adaption and species prototypes use the full-image vector in the shared text/image space.

`cache/quality/image.parquet` records blur percentile (higher is sharper), exposure, texture and patch disagreement, empty probabilities, and tile evidence. Empty scoring blends shared CLIP prompts with a train-only logistic head when both classes have labels. Frames that cross the empty threshold carry `image_noise` for event inference. Tile boxes are normalized quadrants and include the maximum tile similarity by class. Multiple distinct high-scoring species labels indicate possible multiple animals.

Use `python -m src.vision --quality-only` and `python -m src.evaluate --vision --quality-only --degradation` for pixel measurements before weights are available. The diagnostic command writes to `outputs/diagnostics.json`, labels fixture results, and saves `outputs/figures/image_quality_examples.png`. Degradation reports sharpness and visibility on a fixed held-out sample, using the clean manifest's Laplacian distribution as the percentile reference.

## Adaptive fusion and ecology

```bash
python -m src.evaluate --fusion
python -m src.evaluate --fusion --fixture-scores
python scripts/make_habitat_table.py --output data/habitat_table_template.csv
```

Adaptive fusion fits a sigmoid reliability for each modality using its validation-only quality features and whether the calibrated head's top label was correct. The validation augmentations use disjoint modality dropout, audio white noise, and image blur, occlusion and dimming. When validation support is too small or correctness has one outcome, the logs identify the configured quality-weighted fallback. The present reliabilities sum to one after normalization. The class posterior is normalized weighted log pooling, with a uniform evidence term for labels outside an individual head's taxonomy.

Fused novelty is the maximum of each modality's novelty score multiplied by its reliability relative to the strongest available modality. A reliable novel observation can veto a known decision. Confident conflicting claims for the same subject abstain at small posterior margins and reduce winner confidence at large margins. Confident claims from disjoint taxonomies are treated as separate subjects and retained in the record.

The ecological prior multiplies the pooled posterior by `(floor + (1 - floor) * plausibility) ** alpha` before normalization. The prediction records both rankings, ecological flags and surprise. Missing context is neutral and omitted from the plausibility average. The checked-in habitat profiles are illustrative Nilgiris defaults for the synthetic classes. Editable preferences are in `data/habitat_table.csv`. Adaption's unverified suggestions are published separately and any receipt-backed support is capped at 5%.

The diagnostic ablation uses the same paired, labeled known test events for every row. The dropout run draws disjoint audio and image removal groups. `outputs/diagnostics.json` labels simulated scores and contains these diagnostics and conflict examples. `outputs/diversity_report.json` contains observed counts, richness, Shannon diversity and site-level species co-occurrence.

## Explanations and investigation queue

```bash
python -m src.pipeline --stub
python -m src.pipeline --stage explain
```

Use `--stub --stage explain` to regenerate explanations from existing stub artifacts. Run the non-stub command after real prediction and clustering artifacts are available. The same deterministic templates render both modes. Each prediction includes an `evidence_breakdown` with the raw numeric evidence and `numeric_mentions` that map character ranges in the explanation to the corresponding fields and display precision. Gate scores and thresholds are recorded per modality. The explanation reports fused novelty separately.

The investigation score is `0.35 * novelty + 0.25 * cluster_support + 0.15 * evidence_quality + 0.15 * eco_unusualness + 0.10 * recurrence`. Novelty uses the event score. Cluster support divides `log(1 + size)` by `log(1 + largest eligible size)`. Recurrence divides the combined counts of distinct sites and calendar days by the largest eligible total. Singletons and unclustered observations contribute zero to both cluster terms. Evidence quality averages available quality measurements from modalities with fusion weight at least 0.25. It contributes zero when no measurements are available. Ecological unusualness is `1 - plausibility` for a confident ecological surprise and 0.5 otherwise.

Noise and environmental-artifact events retain their prediction and explanation with priority zero. The review queue in `outputs/investigation_queue.csv` contains eligible events in descending priority order and lists their largest evidence contributions.

## Audio and background separation

```bash
python -m src.audio
python -m src.noise --degradation
python scripts/make_spectrograms.py --limit 20
```

Audio is read from the manifest at 32 kHz mono. Fixed-hop windows carry their original time bounds. Repeat padding is used for the model, while quality and onset estimates use the observed samples. `cache/quality/audio.parquet` contains recording and window measurements with corruption and low-quality flags. SNR compares energy above the rolling band-energy percentile with that percentile floor. Sustained sounds and noise without quiet intervals can give the estimator little separation.

`models.audio` selects `panns-cnn14` or `ast-audioset`. PANNs caches its 2048-dimensional vectors and 527 AudioSet probabilities. AST uses mean-pooled spectrogram tokens and resamples model input to 16 kHz internally. If PANNs cannot initialize, the audio stage attempts AST and retains one encoder per run. Set `audio.panns_checkpoint` or `audio.ast_checkpoint` to reuse a downloaded checkpoint. A warm run reports the recording cache hit rate. [PANNs inference](https://github.com/qiuqiangkong/panns_inference) · [AST checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)

The binary classifier trains on real labeled BirdCLEF and allowlisted ESC-50 windows. It preserves the manifest test split and excludes train files that share a held-out source. Window probabilities and rule flags are stored in `cache/quality/audio_noise.parquet`, and recording fractions and segments appear in `outputs/audio_evidence.json`. Low SNR raises a quality flag. Overlap is a hypothesis from concurrent mel-band onsets or from distinct species scores supplied by a downstream head. The held-out metrics and white-noise degradation results are written through `src/evaluate.py`.

`python -m src.audio --quality-only` and `python -m src.noise --quality-only` can run signal diagnostics without checkpoints. Fixture diagnostics label themselves as such. The classifier report requires real labeled source data and pretrained vectors.

## Known species and held-out novelty benchmark

Run from `biodiscover/` after preparing the demo media and generating encoder caches.

```bash
python -m src.ingest.build --dataset demo --require-real
python -m src.pipeline --stage embed
python -m src.pipeline --stage train --no-adaption
python -m src.evaluate --open-set
python scripts/holdout_experiment.py
```

Each modality fits a species classifier on the train split and a temperature on known validation records. Configure PCA, logistic regularization, the optional MLP and audio max pooling under `classification`. Audio probabilities pool biological windows and are renormalized per recording. A recording with no biological windows has no species probability. The novelty model fits a separate train-only PCA on images and recording representatives. It combines nearest-class Mahalanobis distance, cosine kNN distance and calibrated softmax uncertainty using `novelty.weights`.

The thresholds in `cache/models/thresholds.json` are fitted on validation scores grouped by true species. At inference the predicted species selects its threshold. Under ten scored validation examples, the class uses the pooled cutoff and is marked `low_support`. The noise and ambiguity checks also affect how many validation records receive a known decision.

The benchmark uses three seeded pairs of species by default. Set exactly two names in `holdout_species` to run one fixed pair. The script excludes those species and their events from fitting, selects novelty settings using only the remaining training and validation data, then evaluates on the original test split. Its modality diagnostics are in `outputs/holdout_results.json` and `outputs/holdout_experiment/figures/novelty_histogram.png`. Synthetic fixtures are labeled in the output.

## Candidate discovery and class growth

```bash
python -m src.pipeline --stage cluster
python scripts/holdout_experiment.py
python scripts/adaptation_demo.py
```

Discovery clusters novel, ambiguous, and unlabeled events with usable embeddings after excluding noise. UMAP compares shared modalities using the presence masks. The clustering stage writes `outputs/clusters.json` and `outputs/embedding_2d.parquet`. The Parquet table has one row per event, with null coordinates when neither modality has usable embeddings. Concentrated acquisition sites, sources, sessions, or poor signal quality are recorded as environmental artifact reasons.

Set `clustering.use_ssl_projection` to enable contrastive refinement in the pipeline. The holdout benchmark compares both settings on the same event pool and prints silhouette, adjusted Rand index, normalized mutual information, and purity. Held-out membership coverage and assigned-cluster counts are in the JSON report.

The review API accepts `promote_cluster(cluster_id, name, confirm_by)`, `merge_clusters(a, b)`, and `reject_cluster(cluster_id, reason)`. Promotion uses cached features, caps training replay per class, and calibrates the new class on disjoint reviewed events. The new class uses its own validation scores plus the configured ambiguity margin, with low support recorded. Human labels are persisted for subsequent training and inference. The adaptation demo uses isolated heads and reserves unseen events before discovery. It writes a before/after table, `outputs/figures/adaptation_before_after.png`, and the reviewed artifacts under `outputs/adaptation_demo/`.

## Seven-criterion grading report

```bash
python evaluate.py --stub
python evaluate.py --fast
python evaluate.py
```

Run from either project directory. The command writes `metrics.json`, `metrics.md`, and the grading PNGs under the selected `outputs/` directory. Full evaluation refits on three seeded held-out species pairs and rejects overlapping record or event IDs before scoring. Fast evaluation retains the test roster and three draws, caps training and calibration events per class, uses the configured novelty settings, and caps raw-media degradation cohorts. Fast clustering uses cached image crops and feature perturbations for the SSL comparison. The evaluator labels synthetic input and leaves unsupported metrics null.

The empirical recall and precision at 5% FPR describe the test ROC. A separate table applies a cutoff estimated on known validation events to the full labeled test roster. Both deployed gates are scored on the same test roster. Means and sample standard deviations summarize measured draws, and sample counts add event appearances across draws. Selective prediction uses final confidence on accepted decisions and counts coverage against the full known test roster. Clustering fits without access to species labels and includes missed hidden events as unassigned in the reported scores. Investigation yield counts verified hidden test events in the top of the full review queue.

Pipeline timings and ingest audits are matched to the evaluated manifest by SHA-256. The grading report retains the first evaluation runtime for a score fingerprint. It independently repeats the holdout fits and scoring with the same seed and frozen encoder caches. Run the adaptation demo first to include forgetting and new-class accuracy in the grading report.

## Dashboard

```bash
python -m src.pipeline --stub
streamlit run dashboard/app.py
python dashboard/app.py --self-test
python scripts/export_dashboard_figures.py
```

The sidebar filters every observation view. Published benchmark figures and ingest audits describe their original runs. Audio mel previews and visible camera thumbnails are cached and read only from files listed in the manifest. A fixture banner and projection caption identify synthetic results. The static export is saved to `outputs/figures/dashboard_static/` and includes standalone Plotly HTML.

Precomputed audio-only and image-only results appear when `python -m src.evaluate --fusion` publishes `outputs/ablation_per_event.parquet` from fitted heads. Promotion, merge, and rejection require real cluster artifacts. The first review action snapshots the submitted outputs and fitted heads into `outputs_live/`. The sidebar can switch between submitted and live artifacts.
