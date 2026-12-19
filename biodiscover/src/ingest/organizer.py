"""Adapter reserved for the organizer dataset swap in Prompt 12."""

from pandas import DataFrame

from .base import DatasetAdapter


class OrganizerAdapter(DatasetAdapter):
    """Translate the organizer's layout without changing any downstream stage."""

    def build_manifest(self) -> DataFrame:
        """TODO Prompt 12: map organizer paths, annotations and event identifiers."""
        raise NotImplementedError("Organizer adapter awaits the Prompt 12 dataset specification.")
