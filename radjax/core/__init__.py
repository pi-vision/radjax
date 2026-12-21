# radjax/core/__init__.py
"""
Core subpackage for RadJAX.
"""

import sys as _sys

from . import (
    line_rte,
    grid,
    sensor,
    visibilities,
    alma_io,
    consts,
    phys,
    chemistry,
    inference,
    network,
    parallel,
    utils,
    visualization,
)

try:
    from . import casa_io, vis_forward_model
except ImportError:
    pass  # requires radjax[vis]: pip install radjax[vis]

# The neural field models and the original predictors share one module.
neural = network
_sys.modules[__name__ + ".neural"] = network

__all__ = [
    "line_rte",
    "grid",
    "sensor",
    "visibilities",
    "alma_io",
    "consts",
    "phys",
    "chemistry",
    "inference",
    "network",
    "neural",
    "parallel",
    "utils",
    "visualization",
]
