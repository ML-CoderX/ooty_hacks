# Biodiscover — Beyond the Canopy

<!-- review:headline:start -->
Biodiscover reads a manifest of wildlife audio, camera-trap images, and field metadata. It produces known, novel, noise, or ambiguous decisions, groups unfamiliar observations, and ranks them for review. Its adaptive mechanisms are a validation-fitted open-set gate, quality-dependent modality weighting, and reviewer-driven class growth using cached embeddings. Report status **missing_embeddings** · scored draws **0**. Fused accuracy **n/a** · novelty AUROC **n/a** · recall at the FPR target **n/a** · fused gain **n/a** · cluster ARI **n/a** · ECE **n/a**. [Prediction contract](biodiscover/src/schema.py) · [Pipeline](biodiscover/src/pipeline.py) · [Grading report](biodiscover/outputs/metrics.json)
<!-- review:headline:end -->

## Quick start

<!-- review:entry-dir:start -->
Run commands from [biodiscover/](biodiscover/).

~~~bash
cd biodiscover
~~~
<!-- review:entry-dir:end -->

Use the Python environment described in [requirements.txt](biodiscover/requirements.txt). Install the dependencies, acquire the data, and run the real-data preflight before the full pipeline.

~~~bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m src.ingest.build --dataset demo --require-real
bash run_all.sh
python evaluate.py
python scripts/render_readme_tables.py
streamlit run dashboard/app.py
~~~

[The downloader](biodiscover/scripts/download_data.py) records Kaggle setup requirements and source availability. [The stage runner](biodiscover/run_all.sh) defaults to the demo dataset and writes to [outputs/](biodiscover/outputs) and [the embedding cache](biodiscover/cache/embeddings). To inspect the fixture separately, run the pipeline with the stub flag. The dashboard marks those records visibly. [Dashboard](biodiscover/dashboard/app.py)

<!-- review:runtime:start -->
Recorded evaluator time **6.99083 seconds** for this report. Host **Windows AMD64** · CPU `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`. Cold download and real-data end-to-end runtime are unmeasured in this checkout. [Stage timing](biodiscover/outputs/metrics.json)
<!-- review:runtime:end -->

## Rubric map

<!-- review:rubric:start -->
| Criterion | What we built | Where in code | Evidence |
| --- | --- | --- | --- |
| Known-species accuracy | Calibrated modality heads and a fused posterior | [`SpeciesHead.probabilities`](biodiscover/src/classify.py) | [`known_species_recognition.fused.top_1`](biodiscover/outputs/metrics.json) = **n/a** · [Figure](biodiscover/outputs/figures/confusion_matrix_fused.png) |
| Unknown-species detection | Classwise open-set gates and held-out novelty evaluation | [`fit_thresholds`](biodiscover/src/novelty.py) | [`unknown_detection.auroc`](biodiscover/outputs/metrics.json) = **n/a** · [Figure](biodiscover/outputs/figures/roc_novelty.png) |
| Multimodal integration | Quality-weighted pooling, dropout, conflict handling and a soft prior | [`combine_modalities`](biodiscover/src/fusion.py) | [`multimodal_integration.fused_gain_over_best_single`](biodiscover/outputs/metrics.json) = **n/a** · [Figure](biodiscover/outputs/figures/ablation_bar.png) |
| Noise resilience and uncertainty | Background scoring, media degradation and calibration | [`_degrade, _score_fold`](biodiscover/src/benchmark.py) | [`noise_and_uncertainty.ece`](biodiscover/outputs/metrics.json) = **n/a** · [Figure](biodiscover/outputs/figures/reliability_diagram.png) |
| Biological pattern clustering | Shared-modality geometry, optional SSL and artifact screening | [`discover`](biodiscover/src/cluster.py) | [`clustering_quality.without_ssl.ari`](biodiscover/outputs/metrics.json) = **n/a** · [Figure](biodiscover/outputs/figures/cluster_umap.png) |
| Explainability and scientific reasoning | Numeric evidence pointers and a ranked, filtered queue | [`explain_all`](biodiscover/src/explain.py) | [`explainability.consistency_pass_rate`](biodiscover/outputs/metrics.json) = **n/a** · [Figure](biodiscover/outputs/figures/dashboard_static/investigation_queue.png) |
| Overall functionality and innovation | Stage runner, cached encoders, reviewer UI and online class growth | [`run_pipeline`](biodiscover/src/pipeline.py) | [`system.test_events_scored`](biodiscover/outputs/metrics.json) = **0** · [Figure](biodiscover/outputs/figures/dashboard_static/cluster_umap.html) |
<!-- review:rubric:end -->

## Problem-statement checklist

The lettered groups below organize the supplied task brief. The public event listing says the full handout was released at kickoff. Its verbatim A–F bullets are unavailable in this checkout. **Done** means an implemented path has a code or fixture check. **Partial** marks a missing capability, live artifact, or real-data validation. [Event listing](https://ootyhacks.hackhere.in/) · [Grading report](biodiscover/outputs/metrics.json)

| Area and requirement | Status | Code and evidence |
| --- | --- | --- |
| A — Load wildlife audio, camera-trap images and ecological metadata | Done | [Ingest](biodiscover/src/ingest/build.py) builds the shared [manifest](biodiscover/data/manifest.parquet). |
| A — Handle duplicates, corrupt files and missing fields | Done | [Cleaner](biodiscover/src/ingest/clean.py) fingerprints files, flags failures and records missing fields in the [audit](biodiscover/outputs/data_audit.json). |
| A — Preserve unlabeled records and support class imbalance | Done | [Pairing and splitting](biodiscover/src/ingest/pairing.py) preserve an unlabeled split. [Heads](biodiscover/src/classify.py) use class balancing. |
| A — Recognize known species in audio and images | Partial | Pretrained [audio](biodiscover/src/audio_model.py) and [image](biodiscover/src/vision.py) encoders feed calibrated [heads](biodiscover/src/classify.py). Real recognition scores are unavailable. |
| B — Separate biological windows from background noise | Partial | [Noise head](biodiscover/src/noise.py) reads window embeddings and signal flags. Real held-out scores are unavailable. |
| B — Locate overlapping calls or multiple animals | Partial | [Band onsets](biodiscover/src/audio_signal.py), [audio evidence](biodiscover/src/noise.py) and [image tiles](biodiscover/src/vision.py) produce approximate regions and intervals. Instance-level ground truth is unavailable. |
| B — Handle blurred and occluded frames | Partial | [Vision quality and degradation](biodiscover/src/vision_signal.py) and [tile evidence](biodiscover/src/vision.py) are implemented. Real degradation scores are unavailable. |
| C — Fuse modalities and continue with one missing | Done | [Log pooling](biodiscover/src/fusion.py) renormalizes available weights. [Fusion tests](biodiscover/tests/test_fusion_ecology.py) exercise the missing-modality path. |
| C — Weigh reliability and resolve conflicting evidence | Done | [Reliability](biodiscover/src/fusion_inputs.py), [fusion](biodiscover/src/fusion.py) and [event policy](biodiscover/src/fusion_events.py) cover weak evidence, same-subject conflict and separate subjects. |
| C — Abstain on unfamiliar observations | Partial | [Open-set gate](biodiscover/src/novelty.py) and [event policy](biodiscover/src/fusion_events.py) expose novel and ambiguous outcomes. The true false-acceptance rate is unmeasured. |
| D — Group unfamiliar events for investigation | Partial | [Discovery](biodiscover/src/cluster.py) compares baseline and SSL clustering, with artifact controls. Real clustering scores are unavailable. |
| D — Promote a reviewed cluster using cached embeddings | Partial | [Promotion](biodiscover/src/adapt.py) refits lightweight heads and updates novelty thresholds. The [adaptation demo](biodiscover/scripts/adaptation_demo.py) needs matching real caches. |
| E — Check ecological plausibility and flag surprises | Done | [Ecology](biodiscover/src/ecology.py) uses habitat, elevation, season and diel context. [Habitat defaults](biodiscover/data/habitat_table.csv) are illustrative. |
| E — Return confidence and reproducible evidence | Done | [Explanation](biodiscover/src/explain.py) maps rendered values to record fields. [Consistency tests](biodiscover/tests/test_explain.py) parse the displayed numbers. |
| E — Prioritize field follow-up | Done | [Investigation queue](biodiscover/outputs/investigation_queue.csv) ranks eligible events. [Priority rules](biodiscover/src/explain.py) exclude noise and environmental artifacts. |
| F — Integrate Adaption Labs and retain provenance | Partial | [Provider stage](biodiscover/src/adaption_stage.py) supports a verified cache and logs skips. The [log](biodiscover/outputs/adaption_log.json) has no successful export in this run. |
| F — Reproduce metrics and prevent split leakage | Done | [Evaluator](biodiscover/src/evaluate.py) and [split check](biodiscover/src/benchmark.py) enforce event disjointness. [Evaluation tests](biodiscover/tests/test_evaluator.py) cover empty cohorts and operating points. |
| F — Support the organizer dataset swap | Partial | [Organizer adapter](biodiscover/src/ingest/organizer.py) exposes the interface and awaits the dataset schema. |
| Dashboard — Overview and shared filters | Done | [Dashboard](biodiscover/dashboard/app.py) and [overview](biodiscover/dashboard/views.py) show event filters, state counts, saved metrics and the audit. |
| Dashboard — Species detail and modality alternatives | Done | [Species view](biodiscover/dashboard/views.py) shows evidence and reads precomputed alternatives when present. |
| Dashboard — Audio and camera evidence | Done | [Media views](biodiscover/dashboard/media_views.py) show mel overlays, audio playback, paginated frames and tile boxes. |
| Dashboard — Unknown clusters | Done | [Cluster view](biodiscover/dashboard/views.py) shows saved coordinates, artifact flags and representative media. The fixture has an explicitly synthetic layout. |
| Dashboard — Biodiversity and ecology | Done | [Ecology view](biodiscover/dashboard/views.py) shows richness, Shannon diversity, co-occurrence, plausibility and temporal trends. |
| Dashboard — Confidence and priorities | Done | [Confidence view](biodiscover/dashboard/views.py) shows the saved reliability and selective curves and exports the filtered queue. |
| Dashboard — Adaptation and history | Partial | [Review actions](biodiscover/dashboard/review.py) redirect outputs and heads to a live copy. Real actions require fitted artifacts. |
| Dashboard — Headless validation and static views | Done | [AppTest](biodiscover/tests/test_dashboard.py) exercises the tabs. [Static exports](biodiscover/outputs/figures/dashboard_static) open without Streamlit. |

## Architecture

~~~text
Dataset adapters → normalize, audit and split → manifest
                           ↓
               frozen audio / image encoders → cached features
                           ↓
            calibrated heads → per-class novelty gates
                           ↓
                adaptive fusion → ecological prior
                           ↓
             candidate discovery → explanations / queue
                           ↓
             evaluator reports ← artifacts → dashboard

Optional Adaption pilot → attributed review facts → capped ecological / visual evidence
Human review → live copy → head and gate updates using cached features
~~~

| Stage | Responsibility and interface |
| --- | --- |
| [Ingest](biodiscover/src/ingest/base.py) and [runner](biodiscover/src/pipeline.py) | Convert provider layouts into [ManifestRow](biodiscover/src/schema.py), then orchestrate file-based stages. |
| [Audio](biodiscover/src/audio.py), [noise](biodiscover/src/noise.py) and [vision](biodiscover/src/vision.py) | Freeze encoders and store per-media signal, quality and region evidence. |
| [Classification](biodiscover/src/classify.py) and [novelty](biodiscover/src/novelty.py) | Fit lightweight closed-set heads on train. Fit confidence temperatures and novelty thresholds using validation. |
| [Fusion events](biodiscover/src/fusion_events.py) and [ecology](biodiscover/src/ecology.py) | Combine evidence by event, resolve outcomes and record plausibility. |
| [Discovery](biodiscover/src/cluster.py) and [explanation](biodiscover/src/explain.py) | Save candidate clusters, provenance, and investigation priorities. |
| [Evaluation](biodiscover/src/evaluate.py) and [dashboard](biodiscover/dashboard/app.py) | Publish grading metrics and render saved predictions. |

**Shared contract.** [ManifestRow](biodiscover/src/schema.py) includes a unique media ID, event ID, modality, path, nullable label, split, site, timestamp, location, altitude, habitat, season, source, flags and synthetic-pairing indicator. [Prediction](biodiscover/src/schema.py) includes event state, nullable species, confidence and candidate rankings, novelty, cluster, modality weights, quality, ecological and conflict evidence, explanation, priority and the numeric evidence breakdown. [ClusterRecord](biodiscover/src/schema.py) includes members, representatives, centroid, novelty, sites, status and artifact reasons. [JSON predictions](biodiscover/outputs/predictions.json) · [CSV predictions](biodiscover/outputs/predictions.csv) · [Clusters](biodiscover/outputs/clusters.json)

## Adaptive mechanisms and Adaption Labs

- **Open-set gate.** Familiar classes have different novelty distributions. Validation distance scores set classwise thresholds, with a pooled fallback for low support. Inference compares the selected class against its threshold before assigning a known label. The holdout experiment compares that gate with the global baseline on the same test roster. [Thresholds and decisions](biodiscover/src/novelty.py) · [Holdout fit](biodiscover/scripts/holdout_experiment.py)
- **Adaptive fusion.** Noisy audio and poor visual framing can carry unequal evidence. Validation correctness and degraded media fit per-modality reliability, with a configured fallback. Present modalities renormalize and combine in log space. The ablation holds the paired test roster fixed while comparing equal weights, adaptive weights and the ecological prior. [Reliability examples](biodiscover/src/fusion_inputs.py) · [Log pooling](biodiscover/src/fusion.py) · [Benchmark](biodiscover/src/benchmark.py)
- **Online class growth.** A verified candidate can be named by a reviewer. Promotion keeps reviewed train and validation events disjoint, replays old classes, refits lightweight heads, and updates the gate using cached features. The adaptation demo evaluates old and new classes on reserved events. [Promotion](biodiscover/src/adapt.py) · [Adaptation demo](biodiscover/scripts/adaptation_demo.py)

<!-- review:mechanisms:start -->
Validation gates — [`unknown_detection.gate_comparison.adaptive_per_class.hidden_novel_recall`](biodiscover/outputs/metrics.json) = **n/a** against [`unknown_detection.gate_comparison.global_threshold.hidden_novel_recall`](biodiscover/outputs/metrics.json) = **n/a**. Quality weighting — [`multimodal_integration.ablations.fused_equal.top_1`](biodiscover/outputs/metrics.json) = **n/a** against [`multimodal_integration.ablations.fused_adaptive.top_1`](biodiscover/outputs/metrics.json) = **n/a**. Class growth — [`adaptation.forgetting_delta_points`](biodiscover/outputs/metrics.json) = **n/a** and [`adaptation.new_class_accuracy_after`](biodiscover/outputs/metrics.json) = **n/a**.
<!-- review:mechanisms:end -->

**Adaption Labs.** The pilot submits species questions and supplied seed answers, with visual descriptions and ecological fields separated by topic. A successful run supplies an export. The client validates the receipt, matches returned rows to seed questions, and requires HTTPS source links before the advice enters review. Machine-supplied habitat, season, range, activity and description claims stay unverified. The optional vision ablation compares the same test events with and without source-backed description blending. [Species seed](biodiscover/data/adaption/species_seed.csv) · [Provider stage](biodiscover/src/adaption_stage.py) · [Evidence projection](biodiscover/src/adaption_knowledge.py) · [Ablation](biodiscover/src/evaluate.py)

<!-- review:adaption:start -->
Mode **skipped** · Status **missing_api_key** · Dataset ID **n/a** · Run ID **n/a** · Prepared rows **30** · Export rows **n/a** · Quality before **n/a** · Quality after **n/a**. [Adaption run log](biodiscover/outputs/adaption_log.json)

Unverified exported fields in the review file — none exported in the review file. [Review CSV](biodiscover/outputs/adaption_review.csv) · [Ablation keys](biodiscover/outputs/metrics.json)

| Arm | Few-shot accuracy | Held-out novelty AUROC |
| --- | ---: | ---: |
| without adaption | n/a | n/a |
| with adaption | n/a | n/a |

Ablation status **unmeasured**. Reason **synthetic_manifest**.
<!-- review:adaption:end -->

## Data

| Configured source | Use and terms |
| --- | --- |
| [BirdCLEF competition data](https://www.kaggle.com/competitions/birdclef-2024/data) | Xeno-canto focal calls and competition soundscapes. Kaggle lists Creative Commons Attribution–NonCommercial–ShareAlike. Check competition rules and original recording metadata. [Competition rules](https://www.kaggle.com/competitions/birdclef-2024/rules) · [Adapter](biodiscover/src/ingest/birdclef.py) |
| [ESC environmental audio](https://github.com/karolpiczak/ESC-50#license) | Allowlisted environmental background clips. The full collection uses Creative Commons Attribution–NonCommercial. The separately designated subset uses attribution-only terms. [Noise adapter](biodiscover/src/ingest/esc50.py) |
| [ENA camera traps](https://lila.science/datasets/ena24detection) | Eastern North American wildlife images and explicit empty frames. Community Data License Agreement, permissive variant. [Image adapter](biodiscover/src/ingest/camera_trap.py) |

The sources above are configured acquisition targets. The current [download report](biodiscover/data/raw/DOWNLOAD_REPORT.json) records a credential blocker for BirdCLEF. The saved predictions come from the generated fixture. Flagged cross-source pairings and demo species mappings exercise multimodal behavior. Same-species identity and joint occurrence still require field evidence. [Fixture generator](biodiscover/src/stub.py) · [Mapping](biodiscover/data/species_map.csv) · [Pairing code](biodiscover/src/ingest/pairing.py)

<!-- review:audit:start -->
Fixture **yes** · media rows **76** · duplicates removed **0** · corrupt files **n/a**. Missing-value fractions by column — label 0.15789473684210525. [Ingest audit](biodiscover/outputs/data_audit.json) · [Report snapshot](biodiscover/outputs/metrics.json)
<!-- review:audit:end -->

**New data.** Implement [DatasetAdapter.build_manifest](biodiscover/src/ingest/base.py) in the pre-registered [organizer adapter](biodiscover/src/ingest/organizer.py), then invoke the organizer dataset. For a different adapter name, register it in [the registry](biodiscover/src/ingest/__init__.py). The downstream contract remains [ManifestRow](biodiscover/src/schema.py).

## Experiments and results

The [grading report](biodiscover/outputs/metrics.md) compares repeated held-out species draws, validates split disjointness and keeps unsupported measurements null. The empirical ROC operating point and validation-fixed cutoff are separate entries. Dropout uses the same paired test roster. Cluster scores include missed hidden events as unassigned. [Benchmark implementation](biodiscover/src/benchmark.py)

<!-- review:results:start -->
### Paired-event ablation

| Ablation | Top-1 | Top-1 SD | Macro F1 | Balanced accuracy | Draws | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| audio only | n/a | n/a | n/a | n/a | 0 | 0 |
| image only | n/a | n/a | n/a | n/a | 0 | 0 |
| fused equal | n/a | n/a | n/a | n/a | 0 | 0 |
| fused adaptive | n/a | n/a | n/a | n/a | 0 | 0 |
| fused ecological prior | n/a | n/a | n/a | n/a | 0 | 0 |

### Known recognition and held-out novelty

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| audio only · top 1 | n/a | n/a | 0 | 0 | test |
| audio only · top 5 | n/a | n/a | 0 | 0 | test |
| audio only · macro f1 | n/a | n/a | 0 | 0 | test |
| audio only · balanced accuracy | n/a | n/a | 0 | 0 | test |
| image only · top 1 | n/a | n/a | 0 | 0 | test |
| image only · top 5 | n/a | n/a | 0 | 0 | test |
| image only · macro f1 | n/a | n/a | 0 | 0 | test |
| image only · balanced accuracy | n/a | n/a | 0 | 0 | test |
| fused · top 1 | n/a | n/a | 0 | 0 | test |
| fused · top 5 | n/a | n/a | 0 | 0 | test |
| fused · macro f1 | n/a | n/a | 0 | 0 | test |
| fused · balanced accuracy | n/a | n/a | 0 | 0 | test |
| auroc | n/a | n/a | 0 | 0 | test |
| aupr | n/a | n/a | 0 | 0 | test |
| recall at 5pct fpr | n/a | n/a | 0 | 0 | test |
| precision at 5pct fpr | n/a | n/a | 0 | 0 | test |
| gate comparison · adaptive per class · known wrongly novel rate | n/a | n/a | 0 | 0 | test |
| gate comparison · global threshold · known wrongly novel rate | n/a | n/a | 0 | 0 | test |

### Modality dropout and conflict

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| dropout · drop audio 0 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 15 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 30 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 50 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 0 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 15 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 30 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 50 · top 1 | n/a | n/a | 0 | 0 | test |
| fused gain over best single | n/a | n/a | 0 | 0 | test |
| conflicts · count | 0.0000 | 0.0000 | 3 | 0 | test |
| conflicts · resolved correctly | 0.0000 | 0.0000 | 3 | 0 | test |

### Noise robustness and calibration

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| biological vs noise · noise · f1 | n/a | n/a | 0 | 0 | test |
| biological vs noise · biological · f1 | n/a | n/a | 0 | 0 | test |
| ece | n/a | n/a | 0 | 0 | test |
| confidence error auroc | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · clean · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 20 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 10 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 5 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · clean · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 1 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 2 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 3 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · clean · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 1 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 2 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 3 · top 1 | n/a | n/a | 0 | 0 | test |

### Clustering and online class growth

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| without ssl · silhouette | n/a | n/a | 0 | 0 | discovery |
| without ssl · ari | n/a | n/a | 0 | 0 | discovery |
| without ssl · nmi | n/a | n/a | 0 | 0 | discovery |
| without ssl · purity | n/a | n/a | 0 | 0 | discovery |
| without ssl · heldout cluster count | n/a | n/a | 0 | 0 | discovery |
| without ssl · heldout species count | n/a | n/a | 0 | 0 | discovery |
| without ssl · environmental artifact fraction | n/a | n/a | 0 | 0 | discovery |
| with ssl · silhouette | n/a | n/a | 0 | 0 | discovery |
| with ssl · ari | n/a | n/a | 0 | 0 | discovery |
| with ssl · nmi | n/a | n/a | 0 | 0 | discovery |
| with ssl · purity | n/a | n/a | 0 | 0 | discovery |
| with ssl · heldout cluster count | n/a | n/a | 0 | 0 | discovery |
| with ssl · heldout species count | n/a | n/a | 0 | 0 | discovery |
| with ssl · environmental artifact fraction | n/a | n/a | 0 | 0 | discovery |
| injected artifact caught | pass | n/a | 1 | 5 | synthetic_control |
| forgetting delta points | n/a | n/a | 0 | 0 | test |
| new class accuracy before | n/a | n/a | 0 | 0 | test |
| new class accuracy after | n/a | n/a | 0 | 0 | test |
<!-- review:results:end -->

These generated figures may contain unavailable-data panels. [Confusion matrices](biodiscover/outputs/figures) · [Novelty histogram](biodiscover/outputs/figures/novelty_histogram.png) · [Dropout curve](biodiscover/outputs/figures/dropout_curves.png) · [Selective prediction](biodiscover/outputs/figures/selective_prediction.png) · [Static dashboard](biodiscover/outputs/figures/dashboard_static)

![Novelty ROC](biodiscover/outputs/figures/roc_novelty.png)

![Media robustness](biodiscover/outputs/figures/snr_curve.png)

![Cluster projection](biodiscover/outputs/figures/cluster_umap.png)

## Explainability

<!-- review:examples:start -->
Synthetic stub records from [predictions.json](biodiscover/outputs/predictions.json), linked through the [report snapshot](biodiscover/outputs/metrics.json).

> **Known · stub-00** — Fixture prediction of known species blackbird at 0.85 confidence. Audio contributed at weight 0.43 (1 of 1 windows biological, best segment 0.12–0.81 s) and image contributed at weight 0.57 (animal probability 0.85, 2 of 2 scored tiles support blackbird, blur score 0.28, occlusion 0.12). Image novelty 0.03 was below the 0.63 threshold for blackbird. Ecological plausibility was 0.78 with habitat montane woodland contributing 0.88 using synthetic context.

> **Novel · stub-30** — Fixture prediction of possible novel observation with no known species assigned at 0.79 confidence (fused novelty 0.81). Audio contributed at weight 0.51 (1 of 1 windows biological, best segment 0.12–0.81 s) and image contributed at weight 0.49 (animal probability 0.79, 2 scored tiles without a species label, blur score 0.13, occlusion 0.12). Audio novelty 0.81 was above the 0.63 threshold for European badger (high novelty), with kNN distance 0.68. The observation was assigned to cluster 125 with 2 observations at 1 site (ridge), flagged as an environmental artifact.

> **Noise · stub-32** — Fixture prediction of noise with no known species assigned at 0.70 confidence. Audio contributed at weight 0.45 (no biological windows detected, 1 noise window classified as rain, strongest at 0.12–0.81 s with noise score 0.70) and image contributed at weight 0.55 (animal probability 0.30, blur score 0.14, occlusion 0.12).

> **Ambiguous · stub-27** — Fixture prediction of ambiguous observation with no known species assigned at 0.68 confidence. Audio contributed at weight 0.64 (1 of 1 windows biological, best segment 0.12–0.81 s, overlap detected in 1 window) and image contributed at weight 0.36 (animal probability 0.68, 2 of 2 scored tiles support European badger, blur score 0.21, occlusion 0.12), with lower fusion weight. Audio favored red fox (0.82) and image favored European badger (0.79), and the conflict remained unresolved at pooled margin 0.04 and audio novelty 0.35 was below the 0.37 threshold for red fox (borderline), with kNN distance 0.30.
<!-- review:examples:end -->

<!-- review:priority:start -->
Priority = `0.35 × novelty + 0.25 × cluster_support + 0.15 × evidence_quality + 0.15 × eco_unusualness + 0.1 × recurrence`. [Source weights](biodiscover/src/explain.py) · [Report snapshot](biodiscover/outputs/metrics.json)
<!-- review:priority:end -->

Cluster support uses a normalized log-size term. Recurrence uses distinct sites and dates. Evidence quality uses the available reliable modalities. The ecology term uses a neutral default and increases for confident ecological surprises. [Priority function](biodiscover/src/explain.py) · [Queue](biodiscover/outputs/investigation_queue.csv)

## Limitations and honest caveats

- Cross-source demo labels and metadata are illustrative. Field co-occurrence and ecological plausibility in the Nilgiris remain unverified. [Pairing](biodiscover/src/ingest/pairing.py) · [Habitat defaults](biodiscover/data/habitat_table.csv)
- Xeno-canto focal calls and continuous soundscapes differ in background and overlap. Transfer to field soundscapes needs a separate annotated evaluation. [BirdCLEF data](https://www.kaggle.com/competitions/birdclef-2024/data) · [Audio diagnostics](biodiscover/src/noise.py)
- Small holdout support makes rare-class results unstable. Thresholds and hyperparameter selection use validation. Test labels supply evaluation truth. [Validation fit](biodiscover/scripts/holdout_experiment.py) · [Novelty gate](biodiscover/src/novelty.py) · [Scored supports](biodiscover/outputs/metrics.json)
- Biodiscover ships no wildlife detector. Image evidence uses tiles, and audio overlap uses approximate windows and band onsets. [Image regions](biodiscover/src/vision.py) · [Band onsets](biodiscover/src/audio_signal.py)
- Real caches, successful provider receipts and real adaptation measurements are still missing from the current evidence. Additional work would prioritize genuine paired and unpaired field data, independent soundscape calibration, detector validation, and a blind review of novel clusters. [Report](biodiscover/outputs/metrics.json) · [Provider log](biodiscover/outputs/adaption_log.json) · [Adaptation demo](biodiscover/scripts/adaptation_demo.py)

## Reproducibility

<!-- review:versions:start -->
Seed **42** · Python **3.14.7**. numpy `2.4.6` · scikit-learn `1.9.1` · torch `2.13.0` · streamlit `1.57.0`. [Recorded environment](biodiscover/outputs/metrics.json)
<!-- review:versions:end -->

The versions above describe the report host. Use [config.yaml](biodiscover/config.yaml) and the install pins in [requirements.txt](biodiscover/requirements.txt). The evaluator refits the holdout experiment independently when it has scoreable caches. [Runner](biodiscover/src/benchmark.py) · [Model configuration](biodiscover/src/config.py)

| Figures or check | Regeneration |
| --- | --- |
| Grading confusion matrices, ROC, novelty histogram, ablation, dropout, degradation, calibration, selective prediction and UMAP | Run python evaluate.py from the project directory. [Figure publisher](biodiscover/src/evaluation_figures.py) |
| Standalone holdout histogram and adaptation before/after | Run python scripts/holdout_experiment.py and python scripts/adaptation_demo.py. [Holdout](biodiscover/scripts/holdout_experiment.py) · [Adaptation](biodiscover/scripts/adaptation_demo.py) |
| Audio spectrograms and image-quality examples | Run python scripts/make_spectrograms.py and python -m src.evaluate --vision --degradation. [Spectrogram script](biodiscover/scripts/make_spectrograms.py) · [Image diagnostics](biodiscover/src/evaluate.py) |
| Static dashboard projection, richness, queue and audio | Run python scripts/export_dashboard_figures.py. [Exporter](biodiscover/scripts/export_dashboard_figures.py) |
| Tests and README checks | Run python -m pytest tests/ and python scripts/render_readme_tables.py --check --audit-numbers. [Tests](biodiscover/tests) · [README renderer](biodiscover/scripts/render_readme_tables.py) |

## Repository map and team

| Path | Contents |
| --- | --- |
| [src/](biodiscover/src) | Pipeline, model heads, review actions and grading evaluator |
| [data/](biodiscover/data) and [cache/](biodiscover/cache) | Manifest, mappings and generated feature caches |
| [outputs/](biodiscover/outputs) | Predictions, clusters, audit, figures and grading report |
| [dashboard/](biodiscover/dashboard) and [scripts/](biodiscover/scripts) | Review UI, experiments and export utilities |
| [Reviewer notes](biodiscover/docs/reviewer-notes.md) | Setup options, artifacts and attribution |

Team attribution from repository history — **Saad** and **samii**. [Reviewer notes](biodiscover/docs/reviewer-notes.md)

## For reviewers

<!-- review:reviewer-budget:start -->
> Target on prepared real-data caches **10 minutes**. Current grading status **missing_embeddings**. [Grading report](biodiscover/outputs/metrics.json)
>
> From the Biodiscover project directory, with dependencies and real feature caches prepared, run in order.
>
> ~~~bash
> python -m src.ingest.build --dataset demo --require-real
> python evaluate.py --fast
> python scripts/render_readme_tables.py --require-measured
> ~~~
<!-- review:reviewer-budget:end -->
