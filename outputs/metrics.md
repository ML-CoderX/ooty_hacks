# Biodiscover evaluation

Evaluation mode **missing_embeddings**.
Values summarize independent holdout draws when available. Standard deviations use the sample definition.
Sample counts sum test appearances across draws. Null values indicate unavailable measurements.

## Known-species recognition

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| audio only · top 1 | n/a | n/a | 0 | 0 | test |
| audio only · top 5 | n/a | n/a | 0 | 0 | test |
| audio only · macro f1 | n/a | n/a | 0 | 0 | test |
| audio only · macro accuracy | n/a | n/a | 0 | 0 | test |
| audio only · balanced accuracy | n/a | n/a | 0 | 0 | test |
| audio only · confusion matrix | n/a | n/a | 0 | 0 | test |
| audio only · probability coverage | n/a | n/a | 0 | 0 | test |
| image only · top 1 | n/a | n/a | 0 | 0 | test |
| image only · top 5 | n/a | n/a | 0 | 0 | test |
| image only · macro f1 | n/a | n/a | 0 | 0 | test |
| image only · macro accuracy | n/a | n/a | 0 | 0 | test |
| image only · balanced accuracy | n/a | n/a | 0 | 0 | test |
| image only · confusion matrix | n/a | n/a | 0 | 0 | test |
| image only · probability coverage | n/a | n/a | 0 | 0 | test |
| fused · top 1 | n/a | n/a | 0 | 0 | test |
| fused · top 5 | n/a | n/a | 0 | 0 | test |
| fused · macro f1 | n/a | n/a | 0 | 0 | test |
| fused · macro accuracy | n/a | n/a | 0 | 0 | test |
| fused · balanced accuracy | n/a | n/a | 0 | 0 | test |
| fused · confusion matrix | n/a | n/a | 0 | 0 | test |
| fused · probability coverage | n/a | n/a | 0 | 0 | test |

## Unknown detection

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| auroc | n/a | n/a | 0 | 0 | test |
| aupr | n/a | n/a | 0 | 0 | test |
| recall at 5pct fpr | n/a | n/a | 0 | 0 | test |
| precision at 5pct fpr | n/a | n/a | 0 | 0 | test |
| observed fpr | n/a | n/a | 0 | 0 | test |
| scored known | 0.0000 | 0.0000 | 3 | 0 | test |
| scored hidden | 0.0000 | 0.0000 | 3 | 0 | test |
| gate comparison · adaptive per class · known wrongly novel rate | n/a | n/a | 0 | 0 | test |
| gate comparison · adaptive per class · hidden novel recall | n/a | n/a | 0 | 0 | test |
| gate comparison · adaptive per class · novel precision | n/a | n/a | 0 | 0 | test |
| gate comparison · adaptive per class · four state confusion matrix | n/a | n/a | 0 | 0 | test |
| gate comparison · global threshold · known wrongly novel rate | n/a | n/a | 0 | 0 | test |
| gate comparison · global threshold · hidden novel recall | n/a | n/a | 0 | 0 | test |
| gate comparison · global threshold · novel precision | n/a | n/a | 0 | 0 | test |
| gate comparison · global threshold · four state confusion matrix | n/a | n/a | 0 | 0 | test |
| validation fixed 5pct · validation cutoff | n/a | n/a | 0 | 0 | val |
| validation fixed 5pct · known fpr | n/a | n/a | 0 | 0 | test |
| validation fixed 5pct · hidden recall | n/a | n/a | 0 | 0 | test |
| validation fixed 5pct · precision | n/a | n/a | 0 | 0 | test |
| four state confusion matrix | n/a | n/a | 0 | 0 | test |

## Multimodal integration

| Ablation | Top-1 | Top-1 SD | Macro F1 | Balanced accuracy | Draws | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| audio only | n/a | n/a | n/a | n/a | 0 | 0 |
| image only | n/a | n/a | n/a | n/a | 0 | 0 |
| fused equal | n/a | n/a | n/a | n/a | 0 | 0 |
| fused adaptive | n/a | n/a | n/a | n/a | 0 | 0 |
| fused ecological prior | n/a | n/a | n/a | n/a | 0 | 0 |

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| dropout · drop audio 0 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 0 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 0 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 0 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 0 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop audio 15 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 15 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 15 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 15 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 15 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop audio 30 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 30 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 30 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 30 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 30 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop audio 50 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 50 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 50 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 50 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop audio 50 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop image 0 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 0 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 0 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop image 0 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop image 0 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop image 15 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 15 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 15 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop image 15 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop image 15 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop image 30 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 30 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 30 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop image 30 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop image 30 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| dropout · drop image 50 · top 1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 50 · macro f1 | n/a | n/a | 0 | 0 | test |
| dropout · drop image 50 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| dropout · drop image 50 · probability coverage | n/a | n/a | 0 | 0 | test |
| dropout · drop image 50 · events dropped | 0.0000 | 0.0000 | 3 | 0 | test |
| fused gain over best single | n/a | n/a | 0 | 0 | test |
| conflicts · count | 0.0000 | 0.0000 | 3 | 0 | test |
| conflicts · resolved known | 0.0000 | 0.0000 | 3 | 0 | test |
| conflicts · resolved correctly | 0.0000 | 0.0000 | 3 | 0 | test |
| conflicts · resolved accuracy | n/a | n/a | 0 | 0 | test |

## Noise and uncertainty

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| biological vs noise · confusion matrix | n/a | n/a | 0 | 0 | test |
| biological vs noise · noise · precision | n/a | n/a | 0 | 0 | test |
| biological vs noise · noise · recall | n/a | n/a | 0 | 0 | test |
| biological vs noise · noise · f1 | n/a | n/a | 0 | 0 | test |
| biological vs noise · biological · precision | n/a | n/a | 0 | 0 | test |
| biological vs noise · biological · recall | n/a | n/a | 0 | 0 | test |
| biological vs noise · biological · f1 | n/a | n/a | 0 | 0 | test |
| ece | n/a | n/a | 0 | 0 | test |
| confidence error auroc | n/a | n/a | 0 | 0 | test |
| selective prediction | n/a | n/a | 0 | 0 | test |
| calibration by modality · audio only | n/a | n/a | 0 | 0 | test |
| calibration by modality · image only | n/a | n/a | 0 | 0 | test |
| calibration by modality · fused | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · clean · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · clean · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · clean · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · clean · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 20 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 20 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 20 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 20 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 10 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 10 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 10 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 10 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 5 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 5 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 5 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · audio snr · 5 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image blur · clean · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · clean · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · clean · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image blur · clean · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 1 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 1 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 1 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 1 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 2 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 2 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 2 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 2 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 3 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 3 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 3 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image blur · 3 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · clean · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · clean · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · clean · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · clean · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 1 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 1 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 1 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 1 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 2 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 2 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 2 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 2 · probability coverage | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 3 · top 1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 3 · macro f1 | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 3 · balanced accuracy | n/a | n/a | 0 | 0 | test |
| degradation · image occlusion · 3 · probability coverage | n/a | n/a | 0 | 0 | test |
| missing calibrated predictions | 0.0000 | 0.0000 | 3 | 0 | test |

## Clustering quality

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| without ssl · silhouette | n/a | n/a | 0 | 0 | discovery |
| without ssl · ari | n/a | n/a | 0 | 0 | discovery |
| without ssl · nmi | n/a | n/a | 0 | 0 | discovery |
| without ssl · purity | n/a | n/a | 0 | 0 | discovery |
| without ssl · cluster count | n/a | n/a | 0 | 0 | discovery |
| without ssl · heldout cluster count | n/a | n/a | 0 | 0 | discovery |
| without ssl · heldout species count | n/a | n/a | 0 | 0 | discovery |
| without ssl · environmental artifact fraction | n/a | n/a | 0 | 0 | discovery |
| with ssl · silhouette | n/a | n/a | 0 | 0 | discovery |
| with ssl · ari | n/a | n/a | 0 | 0 | discovery |
| with ssl · nmi | n/a | n/a | 0 | 0 | discovery |
| with ssl · purity | n/a | n/a | 0 | 0 | discovery |
| with ssl · cluster count | n/a | n/a | 0 | 0 | discovery |
| with ssl · heldout cluster count | n/a | n/a | 0 | 0 | discovery |
| with ssl · heldout species count | n/a | n/a | 0 | 0 | discovery |
| with ssl · environmental artifact fraction | n/a | n/a | 0 | 0 | discovery |
| injected artifact caught | pass | n/a | 1 | 5 | synthetic_control |

## Explainability

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| explanation coverage | n/a | n/a | 0 | 0 | manifest |
| evidence breakdown coverage | n/a | n/a | 0 | 0 | manifest |
| consistency pass rate | n/a | n/a | 0 | 0 | manifest |
| investigation queue · hidden share top 20 | n/a | n/a | 0 | 0 | review_queue |
| investigation queue · hidden share top 50 | n/a | n/a | 0 | 0 | review_queue |

## System

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| events processed | 0.0000 | n/a | 1 | 0 | manifest |
| test events scored | 0.0000 | n/a | 1 | 0 | test |
| draws requested | 3.0000 | n/a | 1 | 3 | test |
| draws scored | 0.0000 | n/a | 1 | 3 | test |
| synthetically paired events | 36.0000 | n/a | 1 | 40 | manifest |
| wall clock seconds per stage · ingest | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · adaption | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · embed | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · train | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · predict | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · cluster | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · explain | n/a | n/a | 0 | 0 | pipeline |
| wall clock seconds per stage · evaluate | 6.3675 | n/a | 1 | 1 | pipeline |
| failures · corrupt files | n/a | n/a | 0 | 0 | ingest |
| failures · duplicates removed | n/a | n/a | 0 | 0 | ingest |
| failures · missing values total | n/a | n/a | 0 | 0 | ingest |
| failures · missing files | n/a | n/a | 0 | 0 | ingest |
| failures · manifest corrupt media | 0.0000 | n/a | 1 | 76 | manifest |
| failures · manifest missing file | 0.0000 | n/a | 1 | 76 | manifest |
| failures · manifest zero length | 0.0000 | n/a | 1 | 76 | manifest |
| failures · audio · corrupt media | n/a | n/a | 0 | 0 | embed |
| failures · audio · missing file | n/a | n/a | 0 | 0 | embed |
| failures · audio · zero length | n/a | n/a | 0 | 0 | embed |
| failures · image · corrupt media | n/a | n/a | 0 | 0 | embed |
| failures · image · missing file | n/a | n/a | 0 | 0 | embed |
| failures · image · zero length | n/a | n/a | 0 | 0 | embed |
| pipeline failures | n/a | n/a | 0 | 0 | pipeline |
| reproducibility check | n/a | n/a | 0 | 0 | test |

## Adaptation

| Metric | Value | SD | Draws | Samples | Split |
| --- | ---: | ---: | ---: | ---: | --- |
| forgetting delta points | n/a | n/a | 0 | 0 | test |
| old class accuracy before | n/a | n/a | 0 | 0 | test |
| old class accuracy after | n/a | n/a | 0 | 0 | test |
| new class accuracy before | n/a | n/a | 0 | 0 | test |
| new class accuracy after | n/a | n/a | 0 | 0 | test |

## Figures

[confusion matrix audio only](figures/confusion_matrix_audio_only.png) · [confusion matrix image only](figures/confusion_matrix_image_only.png) · [confusion matrix fused](figures/confusion_matrix_fused.png) · [confusion matrix states](figures/confusion_matrix_states.png) · [novelty histogram](figures/novelty_histogram.png) · [roc novelty](figures/roc_novelty.png) · [ablation bar](figures/ablation_bar.png) · [dropout curves](figures/dropout_curves.png) · [snr curve](figures/snr_curve.png) · [reliability diagram](figures/reliability_diagram.png) · [selective prediction](figures/selective_prediction.png) · [cluster umap](figures/cluster_umap.png)
