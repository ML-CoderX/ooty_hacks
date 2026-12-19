# Beyond the Canopy

Mission 02 at Ooty Hacks 2026. Review bird calls and wildlife camera-trap observations, surface unfamiliar biological signals, and send candidate groups to a human for review.

## Run the demo

Use Python 3.11. From the project directory, activate a virtual environment and install the dependencies.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.pipeline --demo --offline
python -m src.evaluate --legacy
python -m src.acceptance --offline
python -m streamlit run dashboard/app.py -- --legacy
```

Offline inference requires the sample inventory, media, and matching feature cache. To build those assets from source, install `requirements-models.txt` and put FFmpeg on your PATH. Download the NACTI CSV ZIP from its dataset page, then run the following commands.

```bash
python -m src.ingest.prepare_demo /path/to/nacti_metadata.csv.zip
python -m src.pipeline --demo
python -m src.evaluate --legacy
```

The supplied inventory and source references can resume missing media downloads with `python -m src.ingest.prepare_demo --resume`. Then run `python -m src.pipeline --demo` to refresh the manifest and populate the pretrained cache. The fixture tests run independently of those downloads. Wildlife audio downloads and the pretrained cache were incomplete during workspace verification.

The first feature extraction run downloads pretrained weights. Later runs reuse valid feature caches. The acquisition script selects a small subset of Creative Commons-licensed recordings and CDLA-Permissive camera-trap images. It writes original media links, licenses, creators where supplied, and SHA-256 hashes to `data/demo/attribution.json`. Demo media is resized or trimmed and resampled. [Wikimedia Commons](https://commons.wikimedia.org/) · [NACTI dataset](https://lila.science/datasets/nacti)

## Model and data flow

| Stage | Behaviour |
| --- | --- |
| Ingestion | The inventory and COCO Camera Traps adapters normalize labels and metadata, flag missing files, remove byte-identical media, and reject duplicates crossing a split. Downstream stages read the manifest and the media paths it contains. |
| Feature extraction | Frozen AST creates vectors for overlapping audio windows. AudioSet scores provide foreground evidence. Frozen MegaDetector locates animals and frozen OpenCLIP ViT-B/32 encodes their crops. Each record saves vectors to `cache/embeddings/<model>/<id>.npy`. The adjacent JSON stores quality, detection coordinates or window times, and a cache fingerprint. |
| Adaptive open-set gate | Class-balanced logistic regression produces independent scores. A train-only prototype and a quantile of held-out event distances define a per-class acceptance radius. Classes with insufficient validation support abstain. |
| Adaptive fusion | SNR, blur, and partial framing proxies set weights for each observation. Usable modalities renormalize to total weight one. Shared species scores combine across supporting modalities. Bird audio and mammal imagery in the demo usually contribute different species candidates. |
| Discovery | DBSCAN groups novel observations in each modality's embedding space. PCA provides a display projection. Ecology compares available site, elevation, habitat, season, and location with training observations. Missing ecological context receives a neutral score. |
| Online class growth | Select reviewed unlabeled examples in Streamlit or pass them to the promotion CLI. The pipeline assigns separate training and calibration events, refits the heads, and updates novelty thresholds using cached features. It records reviewed IDs in `outputs/adaptation_log.json`. Test events stay held out. |

Model references. [AST checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) · [OpenCLIP](https://github.com/mlfoundations/open_clip) · [MegaDetector](https://github.com/agentmorris/MegaDetector)

## Outcomes and evidence

| Outcome | Meaning |
| --- | --- |
| `known` | One species has sufficient evidence and passes its validation gate. |
| `novel` | Foreground evidence is outside the calibrated class ranges. Candidate groups require field review. |
| `noise` | Usable media has no detected foreground above the configured threshold. |
| `ambiguous` | Evidence is weak, unusable, mixed, or supports multiple species. |

The demo pairs independent bird recordings and mammal frames to exercise the multimodal code. These events have `synthetic_pairing=true` and appear separately in evaluation. A supported bird and mammal in the same event produce `ambiguous`, `species=null`, and `conflict=false`. Competing identifications for one image region set `conflict=true`. Audio windows support co-occurring call labels and image detections preserve individual boxes. Audio localization and partial framing scores are approximate.

The legacy prototype reserves `__noise__` for labeled background examples and excludes procedural audio controls from its primary evaluation. Its diagnostic report is `outputs/legacy_metrics.json`.

### Grading report

```bash
python evaluate.py --stub
python evaluate.py --fast
python evaluate.py
```

The grading evaluator uses the Biodiscover pipeline under `biodiscover/`. Prepare its demo manifest and embedding caches first. The root command writes `outputs/metrics.json`, `outputs/metrics.md`, and 150 DPI figures under `outputs/figures/`. Pass `--manifest`, `--cache`, `--inputs`, or `--outputs` to work with isolated artifacts. `--inputs` supplies pipeline timings, data audits, and the adaptation demo report. Unsupported measurements are shown as `n/a`. See [Biodiscover evaluation](biodiscover/README.md#seven-criterion-grading-report) for details.

## Adaption Labs and promotion

`src/adaption_stage.py` implements Prompt 2B using the Adaption Responses API. It sends derived evidence fields and validates the response against supported evidence keys and actions. The review recommends follow-up without changing classification. `outputs/adaption_log.json` identifies live requests, cache hits, and local fallbacks, with response IDs when available. [Adaption Responses API](https://docs.adaptionlabs.ai/inference-stacks/quickstart/)

Set `ADAPTION_API_KEY` in the environment to record live reviews. Run the pipeline without `--offline` and preserve validated entries from `outputs/runtime/adaption/` under `cache/adaption/`. The submission check requires a genuine cached response that replays against the demo evidence.

```bash
python -m src.acceptance --submission
python -m src.promotion CLUSTER_ID "reviewed species name" --approve EVENT_1 --approve EVENT_2 --approve EVENT_3 --approve EVENT_4
```

For organizer data, run `python -m src.ingest --source inventory.csv`, or select `--adapter cct` and provide a COCO Camera Traps JSON and `--media-dir`. Then run the pipeline with the resulting manifest. A custom dataset adapter emits the shared manifest contract in `src/schema.py`.
