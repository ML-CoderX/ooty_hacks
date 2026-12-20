"""Render and audit the checkout and project README from the evaluator's artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import html
import json
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import unquote, urlsplit

PROJECT = Path(__file__).resolve().parents[1]
CHECKOUT = PROJECT.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.evaluation_figures import metrics_markdown
from src.schema import atomic_write

MARKDOWN_LINK = re.compile(r"(!?\[[^\]\n]*\]\()([^\s)]+)(\))")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)*(?:[eE][-+]?\d+)?(?!\w|\.\d)")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

RUBRIC = (
    ("Known-species accuracy", "Calibrated modality heads and a fused posterior",
     "src/classify.py", "SpeciesHead.probabilities", "known_species_recognition.fused.top_1", "confusion_matrix_fused.png"),
    ("Unknown-species detection", "Classwise open-set gates and held-out novelty evaluation",
     "src/novelty.py", "fit_thresholds", "unknown_detection.auroc", "roc_novelty.png"),
    ("Multimodal integration", "Quality-weighted pooling, dropout, conflict handling and a soft prior",
     "src/fusion.py", "combine_modalities", "multimodal_integration.fused_gain_over_best_single", "ablation_bar.png"),
    ("Noise resilience and uncertainty", "Background scoring, media degradation and calibration",
     "src/benchmark.py", "_degrade, _score_fold", "noise_and_uncertainty.ece", "reliability_diagram.png"),
    ("Biological pattern clustering", "Shared-modality geometry, optional SSL and artifact screening",
     "src/cluster.py", "discover", "clustering_quality.without_ssl.ari", "cluster_umap.png"),
    ("Explainability and scientific reasoning", "Numeric evidence pointers and a ranked, filtered queue",
     "src/explain.py", "explain_all", "explainability.consistency_pass_rate",
     "dashboard_static/investigation_queue.png"),
    ("Overall functionality and innovation", "Stage runner, cached encoders, reviewer UI and online class growth",
     "src/pipeline.py", "run_pipeline", "system.test_events_scored", "dashboard_static/cluster_umap.html"),
)
HEADLINES = (
    ("Fused accuracy", RUBRIC[0][4]), ("novelty AUROC", RUBRIC[1][4]),
    ("recall at the FPR target", "unknown_detection.recall_at_5pct_fpr"),
    ("fused gain", RUBRIC[2][4]), ("cluster ARI", RUBRIC[4][4]), ("ECE", RUBRIC[3][4]),
)


def lookup(record: dict, path: str, default=None):
    """Resolve a metric or metadata field by its dotted path."""
    for key in path.split("."):
        if not isinstance(record, dict) or key not in record:
            return default
        record = record[key]
    return record


def shown(value) -> str:
    """Keep source precision and distinguish missing measurements from zeros."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).replace("|", r"\|").replace("\n", " ")


def metric(report: dict, path: str) -> str:
    """Return the display value of a metric envelope."""
    entry = lookup(report, path, {})
    return shown(entry.get("value") if isinstance(entry, dict) else entry)


def metric_reference(report: dict, path: str) -> str:
    """Render a linked metric key and current value."""
    return f"[{code(path)}](outputs/metrics.json) = **{metric(report, path)}**"


def code(value: str) -> str:
    """Use Markdown code formatting for artifact identifiers."""
    tick = chr(96)
    return f"{tick}{value}{tick}"


def table_sections(markdown: str) -> dict[str, list[str]]:
    """Group published table rows under their evaluator section headings."""
    sections: dict[str, list[str]] = defaultdict(list)
    section = ""
    for line in markdown.splitlines():
        if line.startswith("## "):
            section = line.removeprefix("## ")
        elif line.startswith("| "):
            sections[section].append(line)
    return sections


def result_tables(markdown: str) -> str:
    """Copy grading tables with their original formatting and precision."""
    sections = table_sections(markdown)
    plans = (
        ("Known recognition and held-out novelty", (
            ("Known-species recognition", r"^(audio only|image only|fused) · (top 1|top 5|macro f1|balanced accuracy)$"),
            ("Unknown detection", r"^(auroc|aupr|recall at 5pct fpr|precision at 5pct fpr|gate comparison · .*known wrongly novel rate)$"),
        )),
        ("Modality dropout and conflict", (
            ("Multimodal integration", r"^(dropout · .* · top 1|fused gain over best single|conflicts · (count|resolved correctly))$"),
        )),
        ("Noise robustness and calibration", (
            ("Noise and uncertainty", r"^(biological vs noise · .* · f1|ece|confidence error auroc|degradation · .* · top 1)$"),
        )),
        ("Clustering and online class growth", (
            ("Clustering quality", r"^(with(out)? ssl · (silhouette|ari|nmi|purity|heldout (species|cluster) count|environmental artifact fraction)|injected artifact caught)$"),
            ("Adaptation", r"^(forgetting delta points|new class accuracy (before|after))$"),
        )),
    )
    ablation = sections["Multimodal integration"]
    stop = next(i for i, line in enumerate(ablation) if line.startswith("| Metric "))
    pieces = ["### Paired-event ablation", "\n".join(ablation[:stop])]
    for heading, selection in plans:
        rows = []
        for source, pattern in selection:
            for line in sections[source]:
                name = line.split("|", 2)[1].strip()
                if re.match(pattern, name):
                    rows.append(line)
        if not rows:
            raise ValueError(f"Missing published rows for {heading}")
        pieces.extend([f"### {heading}", "\n".join([sections["Unknown detection"][0], sections["Unknown detection"][1], *rows])])
    return "\n\n".join(pieces)


def _rubric(report: dict) -> str:
    lines = ["| Criterion | What we built | Where in code | Evidence |", "| --- | --- | --- | --- |"]
    for label, built, path, function, key, figure in RUBRIC:
        lines.append(f"| {label} | {built} | [{code(function)}]({path}) | "
                     f"{metric_reference(report, key)} · [Figure](outputs/figures/{figure}) |")
    return "\n".join(lines)


def _adaption(report: dict, metadata: dict) -> str:
    log = metadata.get("adaption_run", {})
    fields = (("Mode", "mode"), ("Status", "status"), ("Dataset ID", "dataset_id"), ("Run ID", "run_id"),
              ("Prepared rows" if log.get("mode") == "skipped" else "Input rows", "input_rows"),
              ("Export rows", "output_rows"), ("Quality before", "quality_before"),
              ("Quality after", "quality_after"))
    receipt = " · ".join(f"{label} **{shown(log.get(key))}**" for label, key in fields)
    effect = "adaptation.adaption_effect"
    rows = [f"| {arm.replace('_', ' ')} | {metric(report, f'{effect}.{arm}.few_shot_accuracy')} | "
            f"{metric(report, f'{effect}.{arm}.heldout_novelty_auroc')} |"
            for arm in ("without_adaption", "with_adaption")]
    unresolved = ", ".join(metadata.get("unverified_fact_fields", [])) or "none exported in the review file"
    review = ("This run has no provider export. [Adaption run log](outputs/adaption_log.json)"
              if log.get("status") in {"disabled", "stub_pipeline"} else
              f"Unverified exported fields in the review file — {unresolved}. [Review CSV](outputs/adaption_review.csv)")
    return ("\n".join([
        receipt + ". [Adaption run log](outputs/adaption_log.json)",
        "",
        review + " · [Ablation keys](outputs/metrics.json)",
        "",
        "| Arm | Few-shot accuracy | Held-out novelty AUROC |", "| --- | ---: | ---: |", *rows,
        "",
        f"Ablation status **{shown(lookup(report, effect + '.status'))}**. "
        f"Reason **{shown(lookup(report, effect + '.reason'))}**.",
    ]))


def blocks(report: dict, markdown: str) -> dict[str, str]:
    """Build each generated README block from report entries or published tables."""
    data = lookup(report, "system.readme_evidence", {})
    system = report["system"]
    runtime = data.get("environment", {})
    audit = data.get("audit", {})
    real_snapshot = audit.get("dataset") == "real"
    ingest = "--dataset real" if real_snapshot else "--dataset demo --require-real"
    render = "" if real_snapshot else " --require-measured"
    examples = data.get("examples", {})
    weights = data.get("priority_weights", {})
    results = " · ".join(f"{name} **{metric(report, key)}**" for name, key in HEADLINES)
    if audit.get("manifest_rows") is None:
        audit_text = "A matching ingest audit is unavailable."
    else:
        rates = ", ".join(f"{key} {shown(value)}" for key, value in audit.get("missing_value_rates", {}).items()) or "none reported"
        audit_text = (f"Fixture **{shown(audit.get('fixture'))}** · media rows **{shown(audit.get('manifest_rows'))}** · "
                      f"duplicates removed **{shown(audit.get('duplicates_removed'))}** · "
                      f"corrupt files **{shown(audit.get('corrupt_files'))}**. Missing-value fractions by column — {rates}.")
    example_rows = []
    for state in ("known", "novel", "noise", "ambiguous"):
        item = examples.get(state)
        if item:
            label = html.escape(item["event_id"])
            text = html.escape(" ".join(item["explanation"].split()))
            example_rows.append(f"> **{state.title()} · {label}** — {text}")
        else:
            example_rows.append(f"> **{state.title()}** — no saved example in the report.")
    example_mode = "Synthetic stub records" if data.get("examples_stub") else "Saved prediction records"
    formula = " + ".join(f"{shown(value)} × {key}" for key, value in weights.items())
    versions = " · ".join(f"{name} {code(value)}" for name, value in runtime.get("packages", {}).items())
    elapsed = metric(report, "system.wall_clock_seconds_per_stage.evaluate")
    cpu = f" · CPU {code(runtime['cpu'])}" if runtime.get("cpu") else ""
    summary = ("Biodiscover reads a manifest of wildlife audio, camera-trap images, and field metadata. "
               "It produces known, novel, noise, or ambiguous decisions, groups unfamiliar observations, and ranks them for review. "
               "Its adaptive mechanisms are a validation-fitted open-set gate, quality-dependent modality weighting, and "
               "reviewer-driven class growth using cached embeddings.")
    return {
        "headline": (f"{summary} Report status **{shown(system['status'])}** · scored draws "
                     f"**{metric(report, 'system.draws_scored')}**. {results}. "
                     "[Prediction contract](src/schema.py) · [Pipeline](src/pipeline.py) · [Grading report](outputs/metrics.json)"),
        "runtime": (f"Recorded evaluator time **{elapsed} seconds** for this report. "
                    f"Host **{shown(runtime.get('os'))} {shown(runtime.get('architecture'))}**{cpu}. "
                    "Cold download and real-data end-to-end runtime are unmeasured in this checkout. "
                    "[Stage timing](outputs/metrics.json)"),
        "rubric": _rubric(report),
        "mechanisms": ("Validation gates — "
                       + metric_reference(report, "unknown_detection.gate_comparison.adaptive_per_class.hidden_novel_recall")
                       + " against " + metric_reference(report, "unknown_detection.gate_comparison.global_threshold.hidden_novel_recall")
                       + ". Quality weighting — " + metric_reference(report, "multimodal_integration.ablations.fused_equal.top_1")
                       + " against " + metric_reference(report, "multimodal_integration.ablations.fused_adaptive.top_1")
                       + ". Class growth — " + metric_reference(report, "adaptation.forgetting_delta_points")
                       + " and " + metric_reference(report, "adaptation.new_class_accuracy_after") + "."),
        "adaption": _adaption(report, data),
        "audit": audit_text + " [Ingest audit](outputs/data_audit.json) · [Report snapshot](outputs/metrics.json)",
        "results": result_tables(markdown),
        "examples": f"{example_mode} from [predictions.json](outputs/predictions.json), linked through the [report snapshot](outputs/metrics.json).\n\n"
                    + "\n\n".join(example_rows),
        "priority": f"Priority = {code(formula)}. [Source weights](src/explain.py) · [Report snapshot](outputs/metrics.json)"
                    if formula else "Priority weights are unavailable in this report. [Source weights](src/explain.py)",
        "versions": f"Seed **{shown(system.get('seed'))}** · Python **{shown(runtime.get('python'))}**. "
                    + (versions + ". " if versions else "") + "[Recorded environment](outputs/metrics.json)",
        "reviewer-budget": "\n".join((
            f"> Target on prepared real-data caches **{shown(data.get('reviewer_target_minutes'))} minutes**. "
            f"Current grading status **{shown(system['status'])}**. [Grading report](outputs/metrics.json)",
            ">", "> From the Biodiscover project directory, with dependencies and real feature caches prepared, run in order."
            + (" Select the local real-data profile described in Quick start." if real_snapshot else ""),
            ">", "> ~~~bash", f"> python -m src.ingest.build {ingest}", "> python evaluate.py --fast",
            f"> python scripts/render_readme_tables.py{render}", "> ~~~",
        )),
        "entry-dir": "",
    }


def replace_blocks(text: str, content: dict[str, str]) -> str:
    """Replace marker-delimited blocks while preserving the authored body."""
    for name, value in content.items():
        opening, closing = f"<!-- review:{name}:start -->", f"<!-- review:{name}:end -->"
        pattern = re.escape(opening) + r"\n.*?" + re.escape(closing)
        text, count = re.subn(pattern, lambda _: f"{opening}\n{value}\n{closing}", text, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Expected one marker pair for {name}, found {count}")
    return text


def checkout_readme(text: str) -> str:
    """Rebase project-relative links and show the starting directory at checkout root."""
    def rebase(match: re.Match) -> str:
        prefix, target, end = match.groups()
        if urlsplit(target).scheme or target.startswith(("#", "/")):
            return match[0]
        return prefix + str(PurePosixPath("biodiscover") / target) + end

    entry = "Run commands from [biodiscover/](biodiscover/).\n\n~~~bash\ncd biodiscover\n~~~"
    return replace_blocks(MARKDOWN_LINK.sub(rebase, text), {"entry-dir": entry})


def _numeric_id(token: str):
    try:
        return Decimal(token)
    except InvalidOperation:
        return token


def origins(report: dict) -> dict:
    """Index numeric values and display-rounded representations by their JSON source."""
    values = {}

    def visit(value, name=""):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{name}.{key}".strip("."))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, f"{name}[{i}]")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values.setdefault(_numeric_id(str(value)), name)
            if isinstance(value, float):
                values.setdefault(_numeric_id(f"{value:.4f}"), name)
        elif isinstance(value, str):
            for token in NUMBER.findall(value):
                values.setdefault(_numeric_id(token), name)

    visit(report)
    return values


def check_readme(text: str, destination: Path, report: dict) -> tuple[list[str], dict]:
    """Check every relative link and visible number, returning precise failure locations."""
    errors, sources = [], {}
    known = origins(report)
    for number, line in enumerate(text.splitlines(), 1):
        for match in MARKDOWN_LINK.finditer(line):
            target = urlsplit(match[2])
            if not target.scheme and not target.netloc and target.path and not (destination.parent / unquote(target.path)).exists():
                errors.append(f"{destination}:{number}: missing relative link {match[2]}")
        visible = MARKDOWN_LINK.sub(lambda match: match[1][:-1], COMMENT.sub("", line))
        for token in NUMBER.findall(visible):
            origin = known.get(_numeric_id(token))
            if origin is None:
                errors.append(f"{destination}:{number}: unmatched number {token}")
            else:
                sources.setdefault(token, origin)
    return errors, sources


def main() -> int:
    """Render both README files, or check freshness and list their numeric provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check freshness without writing files")
    parser.add_argument("--audit-numbers", action="store_true", help="List distinct visible numbers and their JSON sources")
    parser.add_argument("--require-measured", action="store_true", help="Reject fixture or unmeasured headline benchmarks")
    args = parser.parse_args()
    outputs = PROJECT / "outputs"
    try:
        report = json.loads((outputs / "metrics.json").read_text(encoding="utf-8"))
        markdown = (outputs / "metrics.md").read_text(encoding="utf-8")
        if markdown.strip() != metrics_markdown(report).strip():
            raise ValueError("metrics.md does not match metrics.json. Run python evaluate.py from biodiscover/.")
        if args.require_measured and (report["system"]["status"] != "measured"
                                      or any(metric(report, key) == "n/a" for _, key in HEADLINES)):
            raise ValueError(f"Real-data headline benchmark is incomplete ({report['system']['status']}).")
        project_path = PROJECT / "README.md"
        rendered = replace_blocks(project_path.read_text(encoding="utf-8"), blocks(report, markdown))
        targets = {project_path: rendered, CHECKOUT / "README.md": checkout_readme(rendered)}
        errors, found = [], {}
        for path, text in targets.items():
            actual = path.read_text(encoding="utf-8")
            if args.check and actual != text:
                errors.append(f"{path}: generated blocks are stale")
            issues, numbers = check_readme(actual if args.check else text, path, report)
            errors.extend(issues)
            found.update(numbers)
            if len(text.splitlines()) > 350:
                errors.append(f"{path}: README exceeds the line budget")
        if errors:
            raise ValueError("\n".join(errors))
        if not args.check:
            for path, text in targets.items():
                if path.read_text(encoding="utf-8") != text:
                    atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
        print(f"Checked both READMEs and all relative links. {len(found)} numeric forms match metrics.json. Mismatches: 0.")
        if args.audit_numbers:
            for token, origin in sorted(found.items()):
                print(f"{token:<24} metrics.json · {origin}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
