"""
base_disk.py

Axisymmetric background disk grids and (optional) H₂ fields.

This module defines :class:`BaseDisk`, a lightweight container for the
(z, r) grids used across parametric and neural models, as well as optional
background hydrogen fields (n_H₂, N_H₂). The grids are typically prepared
once per run and then reused for all forward models.
"""

from __future__ import annotations
from typing import Optional

import jax.numpy as jnp
from flax import struct

@struct.dataclass
class BaseDisk:
    """
    Container for axisymmetric disk grids and optional H₂ background fields.

    Attributes
    ----------
    z : jnp.ndarray, shape (Nz,)
        Vertical grid in astronomical units [AU].
    r : jnp.ndarray, shape (Nr,)
        Radial grid in astronomical units [AU].
    z_r_mesh : jnp.ndarray, shape (Nz, Nr, 2)
        Stacked meshgrid of (z, r) coordinates. The last axis contains
        ``[...,0]=z`` and ``[...,1]=r`` in AU.
    bbox : jnp.ndarray, shape (2, 2)
        Bounding box in cgs units [cm], formatted as
        ``[(z_min, z_max), (r_min, r_max)]``. Used by ray samplers.
    h2_nd : jnp.ndarray, optional, shape (Nz, Nr)
        Local H₂ number density profile n_H₂(z,r) [cm⁻³].
    h2_N : jnp.ndarray, optional, shape (Nr,)
        Vertical H₂ column density profile N_H₂(r) [cm⁻²].

    Notes
    -----
    - The grid coordinates (z, r) are prepared once from disk parameters
      and reused across parametric and neural forward models.
    - Optional H₂ fields can be attached when available (e.g., from
      parametric profiles) but are not required by all models.
    """
    z: jnp.ndarray
    r: jnp.ndarray
    z_r_mesh: jnp.ndarray
    bbox: jnp.ndarray
    h2_nd: Optional[jnp.ndarray] = None
    h2_N: Optional[jnp.ndarray] = None

    @property
    def extent(self):
        return [self.r.min(), self.r.max(), self.z.min(), self.z.max()]

def print_base_params(base: BaseDisk) -> None:
    """Pretty summary of :class:`BaseDisk` grids and H₂ fields."""
    print("BaseDisk (grids + baseline H₂ fields):")
    print(f"  r grid (AU):                  {base.r.shape} "
          f"[{base.r.min():.2f} → {base.r.max():.2f}]")
    print(f"  z grid (AU):                  {base.z.shape} "
          f"[{base.z.min():.2f} → {base.z.max():.2f}]")
    print("")
    if base.h2_nd is not None:
        print(f"  H₂ number density n_H2 (cm^-3): {base.h2_nd.shape}, "
              f"range {base.h2_nd.min():.2e} → {base.h2_nd.max():.2e}")
    if base.h2_N is not None:
        print(f"  H₂ column density N_H2 (cm^-2): {base.h2_N.shape}, "
              f"range {base.h2_N.min():.2e} → {base.h2_N.max():.2e}")
    print("")
    print(f"  Bounding box [cm]:            {base.bbox.tolist()}")
