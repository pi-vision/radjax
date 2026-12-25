"""Reproduce the manuscript's HD 163296 CO(2-1) temperature fit.

From the root of a RadJAX checkout with its dependencies installed, run

    python reproduce_hd163296.py --fits /path/to/HD163296_CO_highres_cen.cm.fits --output ../fit

For a short check, add --steps 8. Reduce --microbatch to 5, 2 or 1 if
memory is limited. Every update draws 50 channels with replacement. Use --resume
with a checkpoint from this script and a new output directory to continue.

This experiment preserves the June 2024 observing and line-width conventions.
The archived temperature CSV (doi:10.5281/zenodo.23081628) is optional and
is used only to measure agreement after training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import signal
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from gofish import imagecube

import grid
import line_rte
import network
import parametric_disk
import sensor
from consts import M_sun, arcsec, au, m_h, pc

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "molecular_tables/molecule_12c16o.inp"
STEPS = 30_000
BATCH = 50
SEED = 42
SIGMA = 0.05  # Loss scale used in the fit, in Jy/beam.
FOV = 14.0  # Arcseconds in the original training crop.
NZ = NR = 500
Z_MAX, R_MAX = 200, 800


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fits", type=Path, required=True, help="Original Flaherty CO(2-1) FITS cube"
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 5, 10), default=10)
    parser.add_argument(
        "--steps",
        type=int,
        default=STEPS,
        help="Stop at this absolute step on the fixed 30,000-step schedule",
    )
    parser.add_argument("--resume", type=Path, help="Training state saved by this script")
    parser.add_argument(
        "--reference", type=Path, help="Optional published 500 by 500 temperature CSV"
    )
    args = parser.parse_args()
    if not 1 <= args.steps <= STEPS:
        parser.error(f"--steps must be between 1 and {STEPS}")
    return args


def digest(file):
    checksum = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def disk_model():
    """Fixed HD 163296 disk and chemistry from the 2024 CO(2-1) notebook."""
    return parametric_disk.DiskFlaherty(
        name="HD163296_CO(2-1)",
        q=-0.27,
        q_in=-0.57,
        r_break=70,
        log_r_c=2.3,
        v_turb=0.06,
        T_atm1=87.0,
        gamma=1.0,
        T_mid1=17.8,
        M_star=2.3 * M_sun,
        r_in=11.0,
        M_gas=0.09 * M_sun,
        co_abundance=1e-4,
        N_dissoc_lo=0.79 * 1.59e21,
        N_dissoc_hi=np.inf,
        freezeout=19.0,
        r_scale=150.0,
        z_q0=70.0,
        delta=1,
        transition=2,
        m_mol=2.37 * m_h,
        molecule_table=str(TABLE),
    )


def network_model():
    return network.PixelPredictor(
        scale=np.array([Z_MAX, R_MAX]),
        posenc_deg=4,
        net_depth=4,
        net_width=64,
        min_val=5.0,
        max_val=400.0,
        offset=0.0,
        do_skip=True,
    )


def disk_grid(disk):
    z = jnp.linspace(0, Z_MAX, NZ)
    r = jnp.linspace(disk.r_in, R_MAX, NR)
    return jnp.meshgrid(z, r, indexing="ij")


def gas_fields(disk, z, r, temperature):
    """Hydrostatic gas density and CO abundance on the cylindrical grid."""
    density = parametric_disk.number_density_profile(
        z,
        r,
        temperature,
        disk.gamma,
        disk.r_in,
        10 ** disk.log_r_c,
        disk.M_gas,
        disk.M_star,
        disk.m_mol,
    )
    column = parametric_disk.surface_density(z, density)
    return density, disk.co_abundance_profile(column, temperature)


def temperature_maps(params):
    """Return temperature and CO fields at the original training coordinates."""
    disk = disk_model()
    z, r = disk_grid(disk)
    coords = jnp.stack((z, r), axis=-1).reshape(-1, 2)
    temperature = network_model().apply({"params": params}, coords).reshape(z.shape)
    density, abundance = gas_fields(disk, z, r, temperature)
    return dict(
        z_au=z[:, 0],
        r_au=r[0],
        temperature_K=temperature,
        co_abundance=abundance,
        co_density_cm3=abundance * density,
    )


def load_checkpoint(path):
    """Read the 2024 MessagePack weights or a state saved by this script."""
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint"
    state = serialization.msgpack_restore(path.read_bytes())
    return int(state["step"]), state["params"]


def observation(path):
    cube = imagecube(str(path), FOV=FOV)
    if cube.data.shape != (115, 282, 282) or not np.isfinite(cube.data).all():
        raise ValueError("Expected a finite 115 x 282 x 282 CO cube after the 14 arcsec crop")

    # The 2024 notebook centers the mean on the FITS rest frequency.
    # The line calculation uses the transition frequency from the CO table.
    freqs = cube.freqax.copy()
    freqs += cube.nu0 - freqs.mean()
    x_sky, y_sky = np.meshgrid(cube.xaxis, cube.yaxis, indexing="xy")
    distance = 122.0
    rays, direction = sensor.pinhole_disk_projection(
        x_sky, y_sky, distance, 100, 47.5, 0.0, 312.0, 2 * Z_MAX
    )
    # Preserve the original renderer's projected-area and beam conventions.
    # This combination is specific to the historical fit.
    fov_cm = 2 * distance * pc * np.tan(FOV * arcsec / 2.0)
    area = (fov_cm / cube.nxpix) ** 2
    beam = cube.beams_per_pix * sensor.beam(cube.dpix, cube.bmaj, cube.bmin, cube.bpa)
    return (
        jnp.asarray(cube.data, dtype=jnp.float32),
        jnp.asarray(freqs),
        rays,
        direction,
        area,
        beam,
    )


def build_model(rays, direction, area, beam):
    disk = disk_model()
    z, r = disk_grid(disk)
    coords = jnp.stack((z, r), axis=-1).reshape(-1, 2)
    bbox = jnp.array([(0.0, au * Z_MAX), (au * disk.r_in, au * R_MAX)])
    polar = grid.spherical_to_zr(grid.cartesian_to_spherical(rays))
    levels, transitions = map(jnp.asarray, line_rte.load_molecular_tables(disk.molecule_table))
    nu0, a_ud, b_ud, b_du = line_rte.einstein_coefficients(
        levels, transitions, transition=disk.transition
    )
    predictor = network_model()
    params = predictor.init_params(coords, seed=SEED)
    state = predictor.init_state(params, STEPS, lr_init=1e-4, lr_final=1e-6)

    @jax.jit
    def render(params, freqs):
        temperature = predictor.apply({"params": params}, coords).reshape(z.shape)
        density, abundance = gas_fields(disk, z, r, temperature)
        # This version of line_rte expects a negative azimuthal velocity.
        velocity = -disk.velocity(z, r, density, temperature)
        gas_nd = grid.interpolate_scalar(abundance * density, polar, bbox)
        gas_t = grid.interpolate_scalar(temperature, polar, bbox, cval=1e-10)
        gas_v = parametric_disk.azimuthal_velocity(
            rays, grid.interpolate_scalar(velocity, polar, bbox)
        )
        n_up, n_dn = line_rte.n_up_down(
            gas_nd, gas_t, levels, transitions, transition=disk.transition
        )
        alpha = line_rte.alpha_total_co(disk.v_turb, gas_t)
        model = line_rte.compute_spectral_cube(
            freqs, gas_v, alpha, n_up, n_dn, a_ud, b_ud, b_du, rays, direction, nu0, area
        )
        return sensor.fftconvolve_vmap(jnp.nan_to_num(model), beam)

    @jax.jit
    def loss_fn(params, observed, freqs):
        return jnp.mean(((observed - render(params, freqs)) / SIGMA) ** 2)

    return state, loss_fn, jax.jit(temperature_maps)


def make_update(loss_fn, microbatch):
    """Average the gradients before taking one Adam step, as on five GPUs."""
    groups = BATCH // microbatch

    @jax.jit
    def update(state, observed, frequencies):
        def gradient(pair):
            return jax.value_and_grad(loss_fn)(state.params, *pair)

        losses, grads = jax.lax.map(
            gradient,
            (
                observed.reshape(groups, microbatch, *observed.shape[1:]),
                frequencies.reshape(groups, microbatch),
            ),
        )
        average = jax.tree.map(lambda g: g.mean(axis=0), grads)
        finite = jnp.all(jnp.stack([jnp.isfinite(g).all() for g in jax.tree.leaves(average)]))
        return state.apply_gradients(grads=average), losses.mean(), finite

    return update


def checkpoint(out, state, maps):
    step = int(state.step)
    fields = jax.device_get(maps(state.params))
    if not np.isfinite(fields["temperature_K"]).all():
        raise FloatingPointError(f"Nonfinite temperature at step {step}")
    file = out / f"checkpoint_{step:05d}.msgpack"
    temp = file.with_suffix(".part")
    temp.write_bytes(serialization.to_bytes(jax.device_get(state)))
    temp.replace(file)
    np.savez(out / f"fields_{step:05d}.npz", **fields)
    print(f"Saved {file.name}", flush=True)


def export(out, state, reference):
    """Evaluate on the publication grid (0 to 800 au, including the inner cavity)."""
    r = np.linspace(0, 800, 500, dtype=np.float32)
    z = np.linspace(0, 200, 500, dtype=np.float32)
    coords = jnp.stack(jnp.meshgrid(z, r, indexing="ij"), axis=-1)
    field = np.asarray(state.apply_fn({"params": state.params}, coords))
    if not np.isfinite(field).all():
        raise FloatingPointError("Nonfinite temperature in export")
    # Preserve both coordinate rows from Supplementary Data 1.
    arr = np.vstack((np.r_[np.nan, r], np.column_stack((z, field))))
    np.savetxt(
        out / "temperature_step30000_500x500.csv",
        arr,
        fmt="%.4f",
        delimiter=",",
        comments="",
        header="z_AU\\r_AU," + ",".join(f"{v:.4f}" for v in r),
    )
    if reference is not None:
        ref = np.loadtxt(reference, delimiter=",", skiprows=1)
        if (
            ref.shape != arr.shape
            or not np.isfinite(ref[1:, 1:]).all()
            or not np.allclose(ref[0, 1:], r, atol=6e-5, rtol=0)
            or not np.allclose(ref[1:, 0], z, atol=6e-5, rtol=0)
        ):
            raise ValueError("Expected the publication CSV on the original (z, r) grid")
        diff = field - ref[1:, 1:]
        print(
            f"Full grid vs reference: MAE {np.abs(diff).mean():.5f} K, "
            f"RMSE {np.sqrt(np.mean(diff**2)):.5f} K"
        )


def main():
    args = arguments()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_prng_impl", "threefry2x32")
    jax.config.update("jax_threefry_partitionable", False)
    print("Device", jax.devices()[0].device_kind, flush=True)
    data, freqs, rays, direction, area, beam = observation(args.fits)
    state, loss_fn, maps = build_model(rays, direction, area, beam)
    update = make_update(loss_fn, args.microbatch)

    # Draw the entire sequence in one go even for a short or resumed run.
    # Separate draws of smaller arrays would change the sampled channels.
    indices = np.asarray(
        jax.random.randint(jax.random.key(SEED), (STEPS, BATCH), 0, len(freqs))
    )
    inputs = dict(
        fits_sha256=digest(args.fits),
        table_sha256=digest(TABLE),
        modules={
            name: digest(ROOT / f"{name}.py")
            for name in ("grid", "sensor", "line_rte", "network", "parametric_disk", "consts")
        },
        script_sha256=digest(Path(__file__)),
        channels_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
    )
    if args.resume:
        prior = json.loads((args.resume.parent / "config.json").read_text())
        if inputs != prior["inputs"]:
            raise ValueError("Inputs, channel order or script differ from the saved run")
        state = jax.device_put(serialization.from_bytes(state, args.resume.read_bytes()))

    start = int(state.step)
    if not 0 <= start < args.steps:
        raise ValueError("The stopping step must exceed the saved optimizer step")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    versions = {
        k: importlib.metadata.version(k)
        for k in ("jax", "jaxlib", "flax", "optax", "numpy", "astropy", "gofish")
    }
    settings = dict(
        inputs=inputs,
        versions=versions,
        args=vars(args),
        start=start,
        seed=SEED,
        batch=BATCH,
        schedule_steps=STEPS,
        sigma=SIGMA,
        fov=FOV,
    )
    (out / "config.json").write_text(json.dumps(settings, default=str, indent=2))
    np.save(out / "channel_indices.npy", indices.astype(np.uint8))

    stopping = False

    def stop_soon(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_soon)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, stop_soon)

    checkpoint(out, state, maps)
    with (out / "loss.csv").open("x", buffering=1, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("zero_based_step", "loss", "log10_loss", "seconds"))
        for i in range(start, args.steps):
            t = time.monotonic()
            ids = indices[i]
            state, loss, finite = update(state, data[ids], freqs[ids])
            loss = float(loss)
            if not np.isfinite(loss) or loss <= 0 or not bool(finite):
                raise FloatingPointError(f"Invalid loss or gradient at step {i}")
            elapsed = time.monotonic() - t
            writer.writerow((i, loss, np.log10(loss), elapsed))
            step = i + 1
            if i < start + 10 or step % 50 == 0:
                print(
                    f"Update {step}/{args.steps} log10(loss)={np.log10(loss):.10f} "
                    f"{elapsed:.3f} s",
                    flush=True,
                )
            if step in (8, 100) or step % 500 == 0 or step == args.steps or stopping:
                checkpoint(out, state, maps)
            if stopping:
                break
    if int(state.step) == STEPS:
        export(out, state, args.reference)
    print(f"Stopped at update {int(state.step)}", flush=True)


if __name__ == "__main__":
    main()
