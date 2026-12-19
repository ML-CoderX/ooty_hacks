"""Evidence-based explanations and investigation priorities."""

from pandas import DataFrame

from .config import ProjectConfig
from .schema import Prediction


def explain_events(
    predictions: list[Prediction], manifest: DataFrame, config: ProjectConfig,
) -> list[Prediction]:
    """Explain each prediction and score its priority for investigation."""
    raise NotImplementedError("Implement evidence-based explanations")
