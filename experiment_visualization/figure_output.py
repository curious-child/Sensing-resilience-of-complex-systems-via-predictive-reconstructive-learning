"""Flat PNG/PDF exports; temporary matplotlib files never enter figures."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import tempfile

from experiment_process.cache import OUTPUT_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES = OUTPUT_ROOT / "experiment_figure"
_matplotlib_directory = None


def prepare_matplotlib():
    """Keep required font-cache files transient and on the project's disk."""
    global _matplotlib_directory
    if "MPLCONFIGDIR" in os.environ:
        return
    if _matplotlib_directory is None:
        _matplotlib_directory = tempfile.TemporaryDirectory(prefix="prism_fonts_")
        os.environ["MPLCONFIGDIR"] = _matplotlib_directory.name
        atexit.register(_matplotlib_directory.cleanup)


def figure_directory(requested=None):
    """Historical figures/* experiment subdirectories now resolve to figures."""
    directory = Path(requested).resolve() if requested is not None else FIGURES
    
    directory.mkdir(parents=True, exist_ok=True)
    return directory


