"""Check adaptive reliability, missing modalities, conflicts and ecological context."""

from pathlib import Path

import pytest

from src.config import Paths, ProjectConfig, get_config
from src.ecology import EcologyPrior, HabitatProfile, assess_plausibility, diversity_report, plausibility
from src.fusion import ModalitySignal, Reliability, ReliabilityExample, combine_modalities, fit_reliability
from src.fusion_events import Event, event_prediction
from src.fusion_inputs import dropout_assignments
from src.ingest.common import manifest_frame, media_row
from src.schema import Evidence, ManifestRow, Quality, State, validate_predictions


@pytest.fixture
def config(tmp_path: Path) -> ProjectConfig:
    """Provide independent manifest and output paths."""
    return get_config().model_copy(update={
        "paths": Paths(data=tmp_path / "data", cache=tmp_path / "cache", outputs=tmp_path / "outputs"),
    })


def quality(snr=None, biological=None, sharpness=None, occlusion=None, brightness=None) -> Quality:
    """Build a quality record for this scenario."""
    return Quality(audio_snr_db=snr, audio_biological_fraction=biological,
                   image_blur=sharpness, image_occlusion=occlusion, image_brightness=brightness)


def event(config, signals, features, *, habitat=None) -> Event:
    """Construct an event with a consistent valid manifest row."""
    row = media_row(config.paths.data / "example.png", "native", "one", "image", "fox", "test",
                    habitat=habitat, site_id="one")
    return Event([ManifestRow.model_validate(row)], signals, features,
                 {name: Evidence(audio_segments=[], image_boxes=[]) for name in ("audio", "image")})


def test_missing_modality_keeps_calibrated_posterior_and_novelty(config) -> None:
    scores = {"fox": 0.85, "deer": 0.15}
    signals = {"image": ModalitySignal(scores, 0.8, State.NOVEL)}
    result = combine_modalities(signals, quality(), config)
    assert result.probabilities == scores
    assert result.weights.model_dump() == {"audio": 0.0, "image": 1.0}
    assert result.novelty == 0.8
    prediction = event_prediction("e", event(config, signals, quality()), Reliability({}), EcologyPrior(config, {}), config)
    assert prediction.state == State.NOVEL and prediction.species is None
    assert prediction.modalities_used == ["image"] and prediction.top_k_fused[0].prob == 0.85
    assert prediction.top_k_final[0].prob == pytest.approx(0.85)
    empty = combine_modalities({}, quality(), config)
    assert empty.modalities == [] and sum(empty.weights.model_dump().values()) == 0


def test_disagreements_use_margin_penalty_and_preserve_separate_subjects(config) -> None:
    signals = {"audio": ModalitySignal({"fox": 0.90, "deer": 0.10}),
               "image": ModalitySignal({"fox": 0.10, "deer": 0.90})}
    prior = EcologyPrior(config, {})
    undecided = event_prediction("e", event(config, signals, quality()), Reliability({}), prior, config)
    assert undecided.state == State.AMBIGUOUS and undecided.conflict and undecided.species is None
    assert undecided.conflict_details.resolution == "ambiguous"
    audio_clear = quality(35, 1, 0, 1, 0)
    decided = event_prediction("e", event(config, signals, audio_clear), Reliability({}), prior, config)
    assert decided.state == State.KNOWN and decided.conflict and decided.species == "fox"
    assert decided.confidence == pytest.approx(decided.top_k_final[0].prob * (1 - config.fusion.conflict_penalty))
    assert decided.conflict_details.resolution == "kept_with_penalty"
    assert validate_predictions([decided.model_dump(mode="json")])[0] == decided

    separate = {"audio": ModalitySignal({"thrush": 0.9, "warbler": 0.1}),
                "image": ModalitySignal({"fox": 0.9, "deer": 0.1})}
    independent = event_prediction("e", event(config, separate, audio_clear), Reliability({}), prior, config)
    assert independent.state == State.AMBIGUOUS and independent.species is None and not independent.conflict
    assert independent.conflict_details.resolution == "separate_subjects"


def test_gate_acceptance_alone_does_not_force_a_low_posterior_species(config) -> None:
    signals = {"image": ModalitySignal({"fox": 0.59, "deer": 0.41}, 0.1, State.KNOWN)}
    result = event_prediction("e", event(config, signals, quality()), Reliability({}), EcologyPrior(config, {}), config)
    assert result.state == State.AMBIGUOUS and result.species is None


def test_log_pool_and_reliability_veto(config) -> None:
    signals = {"audio": ModalitySignal({"fox": 0.81, "deer": 0.19}, .1),
               "image": ModalitySignal({"fox": 0.64, "deer": 0.36}, .9, State.NOVEL)}
    result = combine_modalities(signals, quality(), config, equal=True)
    expected = (0.81 * 0.64) ** .5 / ((0.81 * 0.64) ** .5 + (0.19 * 0.36) ** .5)
    assert result.probabilities["fox"] == pytest.approx(expected)
    assert result.novelty == pytest.approx(.9)
    high_image = quality(-10, .10, 1, 0, .5)
    prediction = event_prediction("e", event(config, signals, high_image), Reliability({}), EcologyPrior(config, {}), config)
    assert prediction.state == State.NOVEL and prediction.novelty_score == pytest.approx(.9)
    high_audio = quality(30, 1, 0, 1, 0)
    prediction = event_prediction("e", event(config, signals, high_audio), Reliability({}), EcologyPrior(config, {}), config)
    assert prediction.state == State.AMBIGUOUS and prediction.novelty_score < .9


def test_reliability_fits_correctness_and_dropout_never_overlaps(config, caplog) -> None:
    good, poor = quality(30, .95), quality(-8, .1)
    examples = [ReliabilityExample(f"val{i}", "audio", good, True) for i in range(12)]
    examples += [ReliabilityExample(f"val{i}", "audio", poor, False, augmented=True) for i in range(12)]
    with caplog.at_level("INFO"):
        estimator = fit_reliability(examples, config)
    assert estimator.predict("audio", good, config) > estimator.predict("audio", poor, config)
    assert "image uses configured fallback" in caplog.text
    removed = dropout_assignments([str(index) for index in range(10)], 42, .3, .3)
    assert len(removed) == 6 and list(removed.values()).count("audio") == 3


def test_plausibility_missing_adjacent_altitude_activity_and_surprise(config) -> None:
    profile = HabitatProfile(frozenset({"shola forest"}), 1200, 2200, frozenset({"winter"}), True)
    profiles = {"fox": profile}
    def check(habitat=None, altitude=None, season=None, hour=None):
        return assess_plausibility("fox", habitat, altitude, season, hour, config=config, profiles=profiles)

    unknown = check()
    assert unknown.score == .5 and not unknown.measured
    assert set(unknown.flags) == {"missing_habitat", "missing_altitude", "missing_season", "missing_time"}
    assert plausibility("unlisted", None, None, None, None, config=config) == .5
    assert check(habitat="woodland").score == 1
    assert check(habitat="grassland").score == .4
    assert check(habitat="scrub").score == .1
    assert 0 < check(altitude=500).score < check(altitude=1000).score < check(altitude=1600).score
    assert check(season="monsoon").score < check(season="winter").score
    assert check(hour=3).score > check(hour=12).score

    sample = event(config, {"image": ModalitySignal({"fox": .98, "deer": .02})}, quality(), habitat="scrub")
    p = event_prediction(sample.rows[0].event_id, sample, Reliability({}), EcologyPrior(config, profiles), config)
    assert p.state == State.KNOWN and p.eco_surprise and p.eco_plausibility == .1
    assert p.top_k_fused[0].prob > p.top_k_final[0].prob
    assert p.investigation_priority >= p.confidence

    data = config.paths.data
    data.mkdir()
    (data / "habitat_table.csv").write_text(
        "demo_species,habitats,altitude_min_m,altitude_max_m,active_seasons,nocturnal,notes\n"
        "fox,shola forest,1200,2200,winter,1,example\n", encoding="utf-8",
    )
    report = diversity_report([p], manifest_frame([sample.rows[0].model_dump()]), config=config)
    assert report["by_site"]["one"]["richness"] == 1
    assert report["cooccurrence"] == {"unit": "site", "species": ["fox"], "matrix": [[1]]}
    assert report["unusual_patterns"]["outside_expected_habitat"][0]["species"] == "fox"
    assert (config.paths.outputs / "diversity_report.json").is_file()
