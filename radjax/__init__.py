"""
RadJAX: JAX-based line radiative transfer for protoplanetary disks.

GPU-accelerated, differentiable modeling of molecular line emission for
protoplanetary disks (e.g., ALMA). This package provides forward models,
I/O utilities, inference helpers, and visualization tools.

Core modules exposed at top level
---------------------------------
- line_rte         : Differentiable line radiative transfer solver
- grid             : Physical / computational grids
- sensor           : Ray geometry, sampling, and instrument model
- visibilities     : Visibility-domain utilities
- alma_io          : ALMA FITS/measurement set I/O helpers
- casa_io          : CASA measurement set visibility I/O
- vis_forward_model: NUFFT visibility-domain forward model + chi²
- consts           : Physical constants
- phys             : Physics utilities
- chemistry        : Abundance / chemistry helpers
- network          : Neural fields and predictors (also available as neural)
- inference        : Inference utilities (e.g., MCMC)
- parallel         : JAX pmap/vmap helpers
- utils            : Misc utilities
- visualization    : Plotting helpers
"""

import sys as _sys

from .core import (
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
    neural,
    parallel,
    utils,
    visualization,
)

try:
    from .core import casa_io, vis_forward_model
except ImportError:
    pass  # requires radjax[vis]: pip install radjax[vis]

from .models import base_disk, broken_power_law, nn_temperature

# Support dotted imports as well as "from radjax import network, neural".
_sys.modules[__name__ + ".network"] = network
_sys.modules[__name__ + ".neural"] = network

__version__ = "0.1.0"

__all__ = [
    
    # Core
    "line_rte",
    "grid",
    "sensor",
    "visibilities",
    "alma_io",
    "casa_io",
    "vis_forward_model",
    "consts",
    "phys",
    "chemistry",
    "inference",
    "parallel",
    "utils",
    "visualization",
    "network",
    "neural",

    # Models
    "base_disk",
    "broken_power_law",
    "nn_temperature",
]
