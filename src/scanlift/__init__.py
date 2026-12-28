"""Paired forecast comparisons and the Scanlift B3 replication."""

from .api import compare_losses, compare_predictions
from .inference import compare, compare_pair

__version__ = "1.1.0"
__all__ = [
    "compare",
    "compare_losses",
    "compare_pair",
    "compare_predictions",
    "reproduce",
]


def reproduce(folder, *, source=None, download=False, workers=1):
    """Replay B3 locally, or refit from the verified original data."""
    from .reproduction import reproduce as _reproduce

    return _reproduce(folder, source=source, download=download, workers=workers)
