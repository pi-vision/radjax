# RadJAX v0.1.0

This manuscript release reproduces the HD 163296 CO(2–1) temperature experiment in *Revealing Fine Structure in Protoplanetary Disks with Physics Constrained Neural Fields*.

It preserves the physics, network, renderer and molecular table from [the July 2024 source](https://github.com/pi-vision/radjax/tree/b49496aa4b64864f5cb95c36e46edd2238c8065d). The two entry points below use that historical module layout. The [source archive cited by the manuscript](https://doi.org/10.5281/zenodo.23921516) is a separate record.

| Goal | Entry point | Input |
| --- | --- | --- |
| Plot the published temperature and derive CO | [Manuscript notebook](notebooks/HD163296_manuscript.ipynb) | The notebook downloads the [published CSV](https://doi.org/10.5281/zenodo.23081628) |
| Evaluate a trained neural field | Same notebook, with `CHECKPOINT` set | Original MessagePack checkpoint or a state from this release |
| Train from seed 42 | [Reproduction script](reproduce_hd163296.py) | Processed Flaherty HD 163296 CO(2–1) FITS cube |

## Set up the environment

Run these commands from the root of the extracted release or a checkout of the `v0.1.0` tag. The [pinned dependencies](requirements.txt) cover the two entry points above. The older exploratory notebooks retain their original environments and paths.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The notebook can run on a CPU. For training on Linux with a compatible NVIDIA GPU and driver, install CUDA support in the same environment.

```bash
python -m pip install "jax[cuda12]==0.7.1"
python -c "import jax; print(jax.devices())"
```

## Inspect temperature and CO

```bash
python -m jupyterlab notebooks/HD163296_manuscript.ipynb
```

Run all cells to plot the published grid. For offline use, download [Supplementary Data 1](https://doi.org/10.5281/zenodo.23081628) and set `CSV` in the first code cell to its local path. To evaluate weights instead, set `CHECKPOINT` to the file, for example `Path("/path/to/checkpoint_30000.msgpack")`. The original Flax `checkpoint_30000/checkpoint` format is also supported.

The published grid has 500 heights from 0 to 200 au and 500 radii from 0 to 800 au. The notebook excludes the inner cavity when deriving the gas density. With a checkpoint, it evaluates the training grid directly, with radii from 11 to 800 au. Differences in grid sampling and temperature rounding can affect the CO boundary near the 19 K freeze-out threshold.

## Retrain on the ALMA cube

Supply the processed, centered CO(2–1) image cube `HD163296_CO_highres_cen.cm.fits` used in the Flaherty et al. (2017) analysis. The FITS cube and original weights are not bundled. The [ALMA Science Archive](https://almascience.eso.org/aq/) provides the underlying observations. Starting from raw visibilities requires separate calibration and imaging. The script expects a 14 arcsec crop with 115 channels, 282 × 282 pixels and approximately 39.68 m/s channel spacing.

Start with eight updates to check the data and GPU. Each invocation writes to a new directory.

```bash
CUBE=/path/to/HD163296_CO_highres_cen.cm.fits
python reproduce_hd163296.py --fits "$CUBE" --output ../check --steps 8
```

For the complete 30,000-update fit, start from the seed or resume the short check. Choose one command.

```bash
# From the seed
python reproduce_hd163296.py --fits "$CUBE" --output ../fit

# From the eight-update checkpoint
python reproduce_hd163296.py --fits "$CUBE" --output ../continued \
    --resume ../check/checkpoint_00008.msgpack
```

- Each update samples 50 channels with replacement. The script averages gradients over five groups of 10 before one Adam update. For less GPU memory, pass `--microbatch 5`, `2` or `1`.
- The full channel sequence and learning-rate schedule are fixed even for short tests. Adam decays linearly from 0.0001 to 0.000001 over 30,000 updates. The original loss scale is 0.05.
- Training uses the historical mean-frequency centering, projected pixel area, beam normalization and line broadening. It uses height-dependent Keplerian rotation without a pressure correction.
- The script saves the loss history, channel indices, optimizer checkpoints and temperature and CO maps. At step 30,000 it also writes a CSV on the publication grid. Supply `--reference /path/to/published.csv` to compute full-grid temperature errors after the fit.

Numerical differences can accumulate across hardware and gradient reductions. Use the published CSV for the manuscript's reported temperature values. Treat a newly trained field as an independent reproduction and compare the image fit and CO-bearing region as well as the full grid.
