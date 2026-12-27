"""Repair the units of a finished spike sorter: split, merge, and find their spikes again."""

from importlib.metadata import PackageNotFoundError, version

from .api import repair_sorting

try:
    __version__ = version("sorting-repair")
except PackageNotFoundError:  # used from a folder without installation
    __version__ = "0+unknown"

__all__ = ["repair_sorting"]
