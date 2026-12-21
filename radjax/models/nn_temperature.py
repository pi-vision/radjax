"""Render axisymmetric temperature fields using the disk physics and ray geometry."""

from __future__ import annotations

from functools import partial
from typing import Any, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from ..core import chemistry as chem
from ..core import phys, sensor
from ..core.consts import m_mol_h
from .base_disk import BaseDisk

__all__ = ["co_from_temperature", "render_from_temperature"]


def co_from_temperature(
    *,
    temperature: jnp.ndarray,      # (nz, nr)
    base_disk: BaseDisk,
    disk_params: Any,
    chem_params: Any,
    pressure_correction: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute derived disk fields (azimuthal velocity and CO number density)
    from a provided temperature field on a fixed (z, r) grid.

    Parameters
    ----------
    temperature : jnp.ndarray, shape (nz, nr)
        Gas temperature [K] defined on the axisymmetric (z, r) grid.
    base_disk : BaseDisk
        Precomputed disk grids and geometry (``z_mesh``, ``r_mesh``, ``bbox``).
    disk_params : Any
        Disk parameter struct. Must provide attributes required by the physics
        routines (e.g., ``gamma``, ``r_in``, ``log_r_c``, ``M_gas``, ``M_star``).
    chem_params : Any
        Chemistry parameter struct. Must provide abundance thresholds and
        coefficients (e.g., ``freezeout``, ``N_dissoc``, ``N_desorp``,
        ``co_abundance``).
    pressure_correction : bool, default=False
        If True, include pressure support when computing azimuthal velocity.

    Returns
    -------
    v_phi : jnp.ndarray, shape (nz, nr)
        Azimuthal velocity [cm/s] on the (z, r) grid.
    co_nd : jnp.ndarray, shape (nz, nr)
        CO number density [cm^-3] on the (z, r) grid.
    """
    z_mesh, r_mesh = base_disk.z_r_mesh[..., 0], base_disk.z_r_mesh[..., 1]

    # hydrostatic number density
    h2_nd = phys.number_density_profile(
        z_mesh, r_mesh, temperature,
        gamma=disk_params.gamma,
        r_in_au=disk_params.r_in,
        r_c_au=10.0 ** disk_params.log_r_c,
        M_gas=disk_params.M_gas,
        M_star=disk_params.M_star,
        m_mol_h=m_mol_h,
    )

    # azimuthal velocity
    v_phi = phys.velocity_profile(
        z_mesh, r_mesh, h2_nd, temperature,
        M_star=disk_params.M_star,
        m_mol_h=m_mol_h,
        pressure_correction=pressure_correction,
    )

    # column density & CO abundance
    h2_N = phys.surface_density(z_mesh, h2_nd)  # [cm^-2]
    Xco  = chem.co_abundance_profile(
        h2_N, temperature,
        freezeout=chem_params.freezeout,
        N_dissoc=chem_params.N_dissoc,
        N_desorp=chem_params.N_desorp,
        co_abundance=chem_params.co_abundance,
    )
    co_nd = Xco * h2_nd

    return v_phi, co_nd


@partial(jax.jit, static_argnames=("backend", "output", "pressure_correction"))
def render_from_temperature(
    *,
    temperature: jnp.ndarray,
    base_disk: BaseDisk,
    disk_params: Any,
    chem_params: Any,
    mol: Any,
    rays: Any,
    freqs: jnp.ndarray,                    # (F,)
    nu0: Optional[float] = None,
    beam_kernel: Optional[jnp.ndarray] = None,  # (ny, nx)
    output: Literal["image","vis"] = "image",
    backend: Literal["vmap","pmap","none"] = "vmap",
    pressure_correction: bool = False,
    vis_args: Optional[dict] = None,
) -> jnp.ndarray:
    """
    Forward-model a spectral cube using a **neural temperature field** on (z, r).

    Parameters
    ----------
    temperature : jnp.ndarray
        temperature field defined on (z, r)
    base_disk : BaseDisk
        Small container with (z, r) grids and `bbox` in cgs.
    disk_params : DiskParams
        Parametric disk parameters for the current model evaluation.
    chem_params : ChemistryParams
        Chemistry thresholds and tracer abundance settings.
    mol : MolecularData
        Molecular line data (energy levels, transitions, Einstein coefficients).
    rays : RayBundle
        Prebuilt camera rays describing the projection geometry.
    nu0 : float, optional
        Rest frequency in Hz. Defaults to the molecular line frequency.
    freqs : jnp.ndarray of shape (F,)
        Frequency grid in Hz at which to compute the spectral cube.
    beam_kernel : jnp.ndarray of shape (ny, nx), optional
        2D beam kernel. If provided, each frequency channel is convolved with it.
        If ``None`` (default), raw model images are returned.
    output : {"image", "vis"}, default="image"
        Select output mode:
          * ``"image"`` – return spectral cube (optionally beam-convolved).
          * ``"vis"`` – placeholder, not implemented.
    backend : {"vmap", "pmap", "none"}, default="vmap"
        Backend for the radiative transfer solver:
          * ``"vmap"`` – vectorized over frequency (fastest single-device).
          * ``"pmap"`` – parallelize across devices (multi-GPU/TPU).
          * ``"none"`` – plain Python loop (slowest, debugging only).
    pressure_correction : bool, optional
        If True, include pressure support in azimuthal velocity.
    vis_args : dict, optional
        Future options for visibility sampling (uv tracks, weights, etc.).

    Returns
    -------
    jnp.ndarray
        (F, ny, nx) image cube (or visibilities in the future, via sensor.render_cube).
    """
    # 1) Build remaining disk fields from the temperature
    v_phi, co_nd = co_from_temperature(
        temperature=temperature,
        base_disk=base_disk,
        disk_params=disk_params,
        chem_params=chem_params,
        pressure_correction=pressure_correction,
    )

    # 2) Sample fields along rays (axisymmetric helper)
    nd_ray, temperature_ray, velocity_ray = sensor.sample_symmetric_disk__along_rays(
        rays=rays,
        bbox=base_disk.bbox,
        co_nd=co_nd,
        temperature=temperature,
        v_phi=v_phi,
    )

    if nu0 is None:
        nu0 = mol.nu0

    # 3) Render target via centralized sensor.render_cube (handles beam/output/backend/vis_args)
    return sensor.render_cube(
        rays=rays,
        nd_ray=nd_ray,
        temperature_ray=temperature_ray,
        velocity_ray=velocity_ray,
        nu0=nu0,
        freqs=freqs,
        v_turb=disk_params.v_turb,
        mol=mol,
        beam_kernel=beam_kernel,
        output=output,
        backend=backend,
        vis_args=vis_args,
    )
