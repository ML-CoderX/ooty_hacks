"""Dataset adapter interface. Dataset layouts stay inside this package."""

from abc import ABC, abstractmethod

from pandas import DataFrame

from ..config import ProjectConfig


class DatasetAdapter(ABC):
    """Convert one dataset into a DataFrame using the ManifestRow contract."""

    def __init__(self, config: ProjectConfig) -> None:
        """Keep project settings available to the adapter."""
        self.config = config

    @abstractmethod
    def build_manifest(self) -> DataFrame:
        """Return normalized media rows with dataset paths and grouped splits."""
        raise NotImplementedError
