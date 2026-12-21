# Three-minute reviewer walkthrough

Prepare the real sample before the live walkthrough. The first run downloads the public checkpoints and restores the checksum-matched pretrained features.

```bash
cd biodiscover
python -m pip install -r requirements.txt
python scripts/prepare_review.py
python dashboard/app.py --self-test
python -m streamlit run dashboard/app.py
```

| Time | Dashboard tab and action | Evidence |
| --- | --- | --- |
| First minute | Open **Overview**, then **Unknown clusters**. Inspect a novel candidate and compare it with the held-out test outcomes. State how often the gate misses unfamiliar observations. | [Four-state confusion matrix](../outputs/figures/confusion_matrix_states.png), [novelty ROC](../outputs/figures/roc_novelty.png), [grading metrics](../outputs/metrics.json). |
| Second minute | Open **Species recognition**. Filter for audio and inspect a recording, then filter for image and inspect a photo. Read the available modality and its weight. | [Prediction records](../outputs/predictions.json). The real sample contains independent observations, so it demonstrates inference with one available modality. Paired-event dropout accuracy has no measured result. |
| Third minute | Open **Adaptation** and inspect an unnamed group. Explain that promotion refits the lightweight heads and novelty statistics using cached features. The prepared run found no eligible pure held-out cluster, so present class growth as an unverified claim. | [Promotion code](../src/adapt.py), [adaptation experiment](../scripts/adaptation_demo.py), and the unmeasured adaptation section of [metrics.json](../outputs/metrics.json). |

Check whether the prepared sample supports the class-growth experiment with the same feature configuration used for prediction.

```bash
python -c "from scripts.prepare_review import review_config; from scripts.adaptation_demo import run_demo; run_demo(review_config())"
```

The experiment keeps its promotion cohort separate from reserved test events and reports an explicit failure if the cohort cannot support a valid demonstration.
