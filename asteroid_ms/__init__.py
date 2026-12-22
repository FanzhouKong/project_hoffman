"""Asteroid: fragment annotation for small-molecule MS/MS spectra.

    from asteroid_ms import Asteroid, annotate_spectrum
    rows = annotate_spectrum("CC(=O)Oc1ccccc1C(=O)O", "[M+H]+", [121.0284, 139.0390])   # one dict per peak
    a = Asteroid("CC(=O)Oc1ccccc1C(=O)O", "[M+H]+")                                     # the class underneath
    a.annotate(121.0284); a.rank(121.0284)

The method is in core.py; annotate.py is the per-spectrum helper and the `asteroid-annotate` command.
"""
from .core import Asteroid, RANKINGS
from .annotate import annotate_spectrum

__version__ = "0.1.0"
__all__ = ["Asteroid", "annotate_spectrum", "RANKINGS", "__version__"]
