# Reviewer notes

The author names used in the README are the display names in the checkout's Git history. No contribution roles are inferred from commit counts.

## Prepared runs

- [Acquisition](../scripts/download_data.py) records source availability and Kaggle setup instructions. Raw datasets and frozen checkpoints are generated locally. The downloader accepts a local bird-audio directory and also supports selecting the public image and noise sources independently.
- [Manifest ingest](../src/ingest/build.py) requires real source media when invoked with the real-data flag. Stubs are a separate smoke test. Preserve the manifest and its matching encoder caches together when transferring a benchmark.
- [The evaluator](../src/evaluate.py) publishes the grading report and [README evidence snapshot](../src/readme_evidence.py). Stage timings describe the measured pass only. The fast benchmark on prepared caches does not include cold downloads or initial feature extraction.
- [Adaption run receipts](../outputs/adaption_log.json) are separate from [class-growth measurements](../scripts/adaptation_demo.py). Provider outputs remain unverified pending review. The receipt-backed cache, dataset availability and real evaluation support are independent prerequisites.

## Other checkout entry points

The checkout also contains an older field-review prototype. Its legacy dashboard remains available via the legacy flag. The current evaluator, review artifacts and dashboard described in the README belong to [Biodiscover](../README.md).

~~~bash
streamlit run dashboard/app.py -- --legacy
~~~
