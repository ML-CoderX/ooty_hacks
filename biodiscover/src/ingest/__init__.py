"""Registry for dataset adapters."""

from .base import DatasetAdapter

_ADAPTERS: dict[str, type[DatasetAdapter]] = {}


def register_adapter(name: str, adapter: type[DatasetAdapter]) -> None:
    """Register a concrete adapter class under a unique CLI name."""
    if not name.strip() or name in _ADAPTERS:
        raise ValueError(f"Expected a unique, nonempty adapter name, got {name!r}")
    if not issubclass(adapter, DatasetAdapter):
        raise TypeError("Dataset adapters must subclass DatasetAdapter")
    _ADAPTERS[name] = adapter


def get_adapter(name: str) -> type[DatasetAdapter]:
    """Look up an adapter class by its CLI name."""
    try:
        return _ADAPTERS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(_ADAPTERS)) or "none registered"
        raise ValueError(f"Unknown dataset adapter {name!r}. Available adapters: {choices}.") from exc
