"""
Neural networks for RadJAX (Flax/JAX).

Provides:
- NeRFMLP: neural field model with configurable encoding and output scaling
- PixelPredictor: small MLP wrapper for per-pixel predictions with positional encodings
- MLP: generic feedforward block with optional skip
- Positional encodings: standard positional encoding
- shard: helper to reshape batches across multiple local devices
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import optax
import yaml
from flax import linen as nn
from flax.serialization import to_bytes
from flax.training import train_state
from flax.training.train_state import TrainState

from .utils import get_real_path

PRNGLike = Union[int, jax.Array]

class PixelPredictor(nn.Module):
    """
    Pixel-wise predictor with positional encoding.

    Parameters
    ----------
    scale : float
        Feature scaling for coordinates before encoding (e.g., bring into [-1, 1]).
    posenc_deg : int, optional
        Number of Fourier frequency bands for positional encoding (0 disables PE),
        by default 3.
    net_depth : int, optional
        Number of hidden layers in the MLP, by default 4.
    net_width : int, optional
        Hidden layer width, by default 64.
    activation : Callable[..., Any], optional
        Activation function for hidden layers, by default ``flax.linen.relu``.
    out_channel : int, optional
        Number of output channels (if 1, the last dimension is squeezed), by default 1.
    out_activation : Callable[..., Any], optional
        Final activation applied to the raw output (e.g., ``sigmoid``), by default
        ``flax.linen.sigmoid``.
    do_skip : bool, optional
        If True, concatenates a skip connection halfway through the MLP, by default True.
    min_val : float, optional
        Minimum of the output range after activation, by default 0.0.
    max_val : float, optional
        Maximum of the output range after activation, by default 1.0.
    offset : float, optional
        Value subtracted from the raw network output before ``out_activation``,
        by default 0.0.
    """
    scale: float
    posenc_deg: int = 3
    net_depth: int = 4
    net_width: int = 64
    activation: Callable[..., Any] = nn.relu
    out_channel: int = 1
    out_activation: Callable[..., Any] = nn.sigmoid
    do_skip: bool = True
    min_val: float = 0.0
    max_val: float = 1.0
    offset: float = 0.0
    
    def init_params(self, coords: jnp.ndarray, seed: PRNGLike = 1) -> dict:
        """Initialize parameters from coordinates and a seed/key.
        
        Parameters
        ----------
        coords : jnp.ndarray
            Input coordinates, shape [..., D].
        seed : int or jax.Array, optional
            PRNG seed or key, by default 1.

        Returns
        -------
        dict
            Flax parameters dictionary.
        """
        key = seed if isinstance(seed, jax.Array) else jax.random.PRNGKey(int(seed))
        params = self.init(key, coords)["params"]
        return params

    def init_state(
        self,
        params: dict,
        num_iters: int = 5_000,
        lr_init: float = 1e-4,
        lr_final: float = 1e-6,
    ) -> train_state.TrainState:
        """
        Create a TrainState with Adam and a polynomial LR decay over `num_iters`.

        Parameters
        ----------
        params : dict
            Model parameters.
        num_iters : int, optional
            Total steps for the LR schedule, by default 5000.
        lr_init : float, optional
            Initial learning rate, by default 1e-4.
        lr_final : float, optional
            Final learning rate, by default 1e-6.

        Returns
        -------
        flax.training.train_state.TrainState
            Training state with optimizer and schedule.
        """
        lr_schedule = optax.polynomial_schedule(
            init_value=lr_init, end_value=lr_final, power=1, transition_steps=num_iters
        )
        tx = optax.adam(learning_rate=lr_schedule)
        return train_state.TrainState.create(apply_fn=self.apply, params=params, tx=tx)
    
    @nn.compact
    def __call__(self, coords):
        """
        Forward pass producing pixel outputs.

        Parameters
        ----------
        coords : jnp.ndarray
            Input coordinates/features, shape [..., D].

        Returns
        -------
        jnp.ndarray
            Network outputs with shape [..., out_channel], or [...,] if
            `out_channel == 1`.
        """
        mlp = MLP(
            net_depth=self.net_depth,
            net_width=self.net_width,
            activation=self.activation,
            out_channel=self.out_channel,
            do_skip=self.do_skip,
        )

        if self.posenc_deg == 0:
            pe = coords / self.scale
        else:
            pe = posenc(coords / self.scale, self.posenc_deg)

        net_output = mlp(pe)
        if self.out_channel == 1:
            net_output = net_output[..., 0] 

        # Range mapping with offset then activation
        pixels = self.out_activation(net_output - self.offset) * (self.max_val - self.min_val) + self.min_val
        return pixels
        
class MLP(nn.Module):
    """
    Simple MLP with optional mid-way skip connection.

    Args:
        net_depth: Number of hidden layers.
        net_width: Hidden width per layer.
        activation: Nonlinearity.
        out_channel: Output channels.
        do_skip: If True, concatenates the input midway through the stack.
    """

    net_depth: int = 4
    net_width: int = 128
    activation: Callable[..., Any] = nn.relu
    out_channel: int = 1
    do_skip: bool = True
  
    @nn.compact
    def __call__(self, x):
        """A simple Multi-Layer Preceptron (MLP) network

        Parameters
        ----------
        x: jnp.ndarray(float32), 
            [batch_size * n_samples, feature], points.

        Returns
        -------
        out: jnp.ndarray(float32), 
            [batch_size * n_samples, out_channel].
        """
        dense_layer = functools.partial(nn.Dense, kernel_init=jax.nn.initializers.he_uniform())

        if self.do_skip:
            skip_layer = self.net_depth // 2

        inputs = x
        for i in range(self.net_depth):
            x = dense_layer(self.net_width)(x)
            x = self.activation(x)
            if self.do_skip:
                if i % skip_layer == 0 and i > 0:
                    x = jnp.concatenate([x, inputs], axis=-1)
        out = dense_layer(self.out_channel)(x)

        return out

def posenc(x: jnp.ndarray, deg: int) -> jnp.ndarray:
    """
    Concatenate `x` with a positional encoding of `x` with degree `deg`.
    Instead of computing [sin(x), cos(x)], we use the trig identity
    cos(x) = sin(x + pi/2) and do one vectorized call to sin([x, x+pi/2]).

    Parameters
    ----------
    x : jnp.ndarray
        Input in radians (ideally scaled to [-pi, pi]), shape [..., D].
    deg : int
        Number of frequency bands (0 disables encoding).

    Returns
    -------
    jnp.ndarray
        Encoded features, shape [..., D + 2*D*deg].
    """
    if deg == 0:
        return x
    scales = jnp.array([2**i for i in range(deg)])
    xb = jnp.reshape((x[..., None, :] * scales[:, None]),
                     list(x.shape[:-1]) + [-1])
    four_feat = safe_sin(jnp.concatenate([xb, xb + 0.5 * jnp.pi], axis=-1))
    return jnp.concatenate([x] + [four_feat], axis=-1)
    
def shard(xs):
    """Split data into shards for multiple devices along the first dimension."""
    return jax.tree.map(lambda x: x.reshape((jax.local_device_count(), -1) + x.shape[1:]), xs)


def safe_sin(x: jnp.ndarray) -> jnp.ndarray:
    """
    Numerically safer sine with large-input wrapping.

    Parameters
    ----------
    x : jnp.ndarray
        Input array.

    Returns
    -------
    jnp.ndarray
        sin(x mod 100π), same shape as input.
    """
    return jnp.sin(x % (100 * jnp.pi))


Array = jnp.ndarray
PRNGKey = jax.Array

class OutputNormalizer(nn.Module):
    """
    Flexible output normalization layer.

    Parameters
    ----------
    activation : Callable, optional
        Activation function applied to the network output. Defaults to sigmoid.
    min_val : float, optional
        Minimum output value after rescaling. Default 0.0.
    max_val : float, optional
        Maximum output value after rescaling. Default 1.0.
    offset : float, optional
        Offset applied to raw output before activation. Default 0.0.
    """
    activation: Callable = nn.sigmoid
    min_val: float = 0.0
    max_val: float = 1.0
    offset: float = 0.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Shift and activate
        x_act = self.activation(x - self.offset)
        # Scale into range [min_val, max_val]
        return x_act * (self.max_val - self.min_val) + self.min_val

class PositionalEncoding(nn.Module):
    """Fourier positional encoding used in neural fields.

    Parameters
    ----------
    num_frequencies : int
        Number of frequency bands (L). Total expansion multiplies input
        dimension by (2*L + 1) when ``include_input=True``.
    scale : float or Array
        Scale applied to input before encoding. If scalar, a global scale is
        used for all dimensions. If an array of shape ``(D,)``, it is applied
        per-dimension (e.g., different scales for r and z).
    include_input : bool
        Whether to concatenate the scaled raw input coordinates.
    log_sampling : bool
        If True, uses frequencies ``2^k``; else uses linear ``1..L``.
    """
    num_frequencies: int = 3
    scale: Array | float = 1.0
    include_input: bool = True
    log_sampling: bool = True

    @nn.compact
    def __call__(self, x: Array) -> Array:
        # Normalize scale to be broadcastable to x
        s = jnp.asarray(self.scale, dtype=x.dtype)
        if s.ndim == 1 and s.shape[0] != x.shape[-1]:
            raise ValueError(
                f"scale shape {tuple(s.shape)} must be (), (D,) or broadcastable to x.shape[-1]={x.shape[-1]}"
            )
        # x_scaled: [*, D]
        x_scaled = x / s

        if self.num_frequencies == 0:
            return x_scaled if self.include_input else jnp.zeros_like(x_scaled)

        freqs = (2.0 ** jnp.arange(self.num_frequencies)
                 if self.log_sampling else
                 1.0 + jnp.arange(self.num_frequencies))  # [L]

        # Build PE: [*, D] -> [*, D, L] -> [*, D*L]
        xb = x_scaled[..., None, :] * freqs[:, None]       # broadcast freqs over D
        xb = xb.reshape((*x_scaled.shape[:-1], -1))        # [*, D*L]

        enc = safe_sin(jnp.concatenate([xb, xb + 0.5 * jnp.pi], axis=-1))  # [*, 2*D*L]

        return jnp.concatenate([x_scaled, enc], axis=-1) if self.include_input else enc

class NeRFMLP(nn.Module):
    """
    Neural-field MLP with positional encoding, skip connections,
    and optional output normalization.

    Parameters
    ----------
    out_dim : int
        Output feature dimension.
    hidden_dim : int, default=128
        Width of hidden layers.
    depth : int, default=4
        Number of hidden layers.
    skips : Sequence[int], default=(2,)
        Indices where the PE input is concatenated for skip connections.
    pe : PositionalEncoding, default=PositionalEncoding()
        Positional encoding submodule.
    activation : Callable, default=nn.silu
        Hidden-layer activation function.
    dropout_rate : float, default=0.0
        Dropout rate in hidden layers. Only active if ``train=True``.
    out_activation : Callable, default=nn.sigmoid
        Activation applied to the final dense output.
        Use ``jax.nn.identity`` for raw linear outputs.
    min_val : float, default=0.0
        Minimum value after output normalization.
    max_val : float, default=1.0
        Maximum value after output normalization.
    offset : float, default=0.0
        Value subtracted before applying ``out_activation``.
    """

    out_dim: int
    hidden_dim: int = 128
    depth: int = 4
    skips: Sequence[int] = (2,)
    pe: PositionalEncoding = PositionalEncoding()
    activation: Callable[[Array], Array] = nn.silu
    dropout_rate: float = 0.0
    # output normalization parameters
    out_activation: Callable[[Array], Array] = nn.sigmoid
    min_val: float = 0.0
    max_val: float = 1.0
    offset: float = 0.0

    @nn.compact
    def __call__(self, x: Array, *, train: bool = False) -> Array:
        # choose kernel initializer based on activation
        if self.activation in (nn.relu, jax.nn.relu):
            kernel_init = jax.nn.initializers.he_uniform()
        elif self.activation in (nn.silu, jax.nn.silu):
            kernel_init = jax.nn.initializers.glorot_uniform()
        else:
            kernel_init = jax.nn.initializers.lecun_uniform()

        xin = self.pe(x)
        h = xin
        for i in range(self.depth):
            h = nn.Dense(self.hidden_dim, kernel_init=kernel_init)(h)
            h = self.activation(h)
            if self.dropout_rate > 0:
                h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=not train)
            if i in self.skips:
                h = jnp.concatenate([h, xin], axis=-1)

        raw = nn.Dense(self.out_dim, kernel_init=kernel_init)(h)
        if self.out_activation is nn.tanh or self.out_activation == jax.nn.tanh:
            out = 0.5 * (self.max_val - self.min_val) * jax.nn.tanh(raw) + 0.5 * (self.max_val + self.min_val)
        if self.out_activation is nn.sigmoid:
            out = self.out_activation(raw - self.offset) * (self.max_val - self.min_val) + self.min_val
        else:
            # linear or other activations
            out = self.out_activation(raw - self.offset)
        return out

# -----------------------------------------------------------------------------
# Train utilities
# -----------------------------------------------------------------------------
class RadJAXTrainState(TrainState):
    """Train state with optional RNG and EMA parameters."""
    rng: Optional[PRNGKey] = None
    ema_params: Optional[Dict[str, Any]] = None


def create_train_state(
    *,
    model: nn.Module,
    example_inputs: Array,
    tx:optax.GradientTransformation,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
) -> RadJAXTrainState:
    """Initialize parameters and optimizer for a Flax model.

    Parameters
    ----------
    model : nn.Module
        Flax Linen module (e.g., NeRFMLP).
    example_inputs : Array
        Example batch used for parameter shape/initialization.
    learning_rate : float
        Scalar LR (ignored if `tx` provided).
    weight_decay : float
        Weight decay for AdamW (ignored if `tx` provided).
    tx : optax.GradientTransformation, optional
        Custom optimizer. Defaults to AdamW.
    seed : int
        Seed for parameter init and RNG in the TrainState.
    """
    rng = jax.random.PRNGKey(seed)
    rng, params_key, dropout_key = jax.random.split(rng, 3)

    variables = model.init({"params": params_key, "dropout": dropout_key}, example_inputs, train=True)
    params = variables["params"]

    if tx is None:
        tx = optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay)

    return RadJAXTrainState(
        step=0,
        apply_fn=model.apply,
        params=params,
        tx=tx,
        opt_state=tx.init(params),
        rng=rng,
        ema_params=None,
    )


def chi2_loss(pred: Array, target: Array, sigma: Optional[Array] = None) -> Array:
    """Chi-squared loss with flexible sigma.

    Parameters
    ----------
    pred : Array
        Predicted values in the observation space (image or vis).
    target : Array
        Observed values in the same space as `pred`.
    sigma : Array or scalar, optional
        Uncertainty. Can be scalar, per-channel map, or per-visibility.
        If None, assumes unit variance (reduces to MSE).

    Returns
    -------
    Array
        Mean chi-squared over all elements.
    """
    if sigma is None:
        return jnp.mean((pred - target) ** 2)
    sig = jnp.asarray(sigma)
    try:
        sig = jnp.broadcast_to(sig, target.shape)
    except Exception as e:
        raise ValueError(
            f"sigma shape {sig.shape} not broadcastable to target shape {target.shape}"
        ) from e
    return jnp.mean(((pred - target) / sig) ** 2)

def make_train_step(
    model: nn.Module,
    *,
    obs_operator: Callable[..., Array] = lambda x, **_: x,
    loss_fn: Callable[..., Array] = chi2_loss,
):
    """
    Construct a JIT-compatible training step.

    This wraps a Flax model, an observation operator (e.g., mapping
    temperature → spectral cube), and a loss function into a single
    callable. The returned function updates the optimizer state and
    computes metrics each step.

    Parameters
    ----------
    model : flax.linen.Module
        Flax neural network to be trained. Must accept inputs ``x`` and
        return model outputs (e.g., a temperature grid).
    obs_operator : Callable[..., Array], optional
        Function mapping model outputs to observation space. Must accept
        ``obs_operator(model_out, **obs_inputs)`` and return predictions
        with the same shape as the target data. Defaults to identity.
    loss_fn : Callable, optional
        Loss function with signature ``loss_fn(pred_obs, target_obs, sigma)``
        returning a scalar loss. Defaults to :func:`chi2_loss`.

    Returns
    -------
    train_step : Callable
        Function with signature::

            train_step(
                state: RadJAXTrainState,
                x: Array,
                y: Array,
                sigma: Optional[Array] = None,
                obs_inputs: Optional[dict] = None
            ) -> Tuple[RadJAXTrainState, dict]

        where:

        - ``state`` : Training state containing parameters, optimizer state,
          RNG, and step counter.
        - ``x`` : Input batch to the model (e.g., grid coordinates).
        - ``y`` : Target observations (e.g., spectral cube or visibilities).
        - ``sigma`` : Optional noise level(s) for chi² loss weighting.
        - ``obs_inputs`` : Dict of additional context for the observation
          operator (e.g., ``rays``, ``freqs``, ``beam_kernel``,
          ``base_disk``, ``disk_params``, ``chem_params``, ``mol``).

        The returned tuple contains:

        - ``new_state`` : Updated training state.
        - ``metrics`` : Dictionary of logged values (at least ``{"chi2": loss}``).

    Notes
    -----
    - To avoid JAX tracing large arrays as constants, pass heavy objects
      (``rays``, frequency grids, beam kernels, etc.) via ``obs_inputs``.
    - For dataclasses with non-numeric fields, mark them with
      ``flax.struct.field(pytree_node=False)`` so they remain JAX-compatible.
    """
    @jax.jit
    def train_step(
        state: RadJAXTrainState,
        x: Array,
        y: Array,
        sigma: Optional[Array] = None,
        obs_inputs: Optional[Dict[str, Any]] = None,
    ):
        if obs_inputs is None:
            obs_inputs = {}

        rng, dropout_key = jax.random.split(state.rng)

        def loss_with_params(params):
            # NN forward
            model_out = model.apply(
                {"params": params}, x, train=True, rngs={"dropout": dropout_key}
            )
            # Map to observation space; pass context as kwargs (dynamic pytree)
            pred_obs = obs_operator(model_out, **obs_inputs)
            loss_val = loss_fn(pred_obs, y, sigma)
            return loss_val, (pred_obs, model_out)

        (loss_val, (pred_obs, model_out)), grads = jax.value_and_grad(
            loss_with_params, has_aux=True
        )(state.params)

        updates, new_opt_state = state.tx.update(grads, state.opt_state, state.params)
        new_params = optax.apply_updates(state.params, updates)

        new_state = state.replace(
            step=state.step + 1, params=new_params, opt_state=new_opt_state, rng=rng
        )
        metrics = {"chi2": loss_val}
        return new_state, metrics

    return train_step


def make_multi_isotope_train_step(
    model: nn.Module,
    *,
    obs_operators: Sequence[Callable[..., Array]],
    loss_fn: Callable[..., Array] = chi2_loss,
    weights: Optional[Sequence[float]] = None,
):
    """
    Construct a JIT-compatible training step for multi-isotope supervision.

    Trains a single temperature model supervised by multiple isotope observations
    simultaneously. Each isotope has its own observation operator (with different
    molecular data, beam kernels, frequency grids).

    Parameters
    ----------
    model : flax.linen.Module
        Flax neural network to be trained (e.g., temperature field).
    obs_operators : Sequence[Callable[..., Array]]
        List of observation operators, one per isotope. Each must accept
        ``obs_operator(model_out, **obs_inputs)`` and return predictions.
    loss_fn : Callable, optional
        Loss function with signature ``loss_fn(pred_obs, target_obs, sigma)``
        returning a scalar loss. Defaults to :func:`chi2_loss`.
    weights : Sequence[float], optional
        Relative weights for each isotope's loss. If None, uses equal weights.
        Will be normalized to sum to 1.0.

    Returns
    -------
    train_step : Callable
        Function with signature::

            train_step(
                state: RadJAXTrainState,
                x: Array,
                y_list: Sequence[Array],
                sigma_list: Sequence[Optional[Array]],
                obs_inputs_list: Sequence[Dict[str, Any]]
            ) -> Tuple[RadJAXTrainState, dict]

        where:

        - ``state`` : Training state.
        - ``x`` : Input batch to model (e.g., grid coordinates).
        - ``y_list`` : List of target observations, one per isotope.
        - ``sigma_list`` : List of noise levels, one per isotope.
        - ``obs_inputs_list`` : List of dicts with observation context per isotope
          (e.g., ``rays``, ``freqs``, ``mol``, ``beam_kernel``, etc.).

        Returns updated state and metrics including per-isotope chi2.

    Notes
    -----
    All isotopes must be rendered from the **same temperature field** but with
    different chemistry, molecular data, and observation geometry.
    """
    n_isotopes = len(obs_operators)
    if weights is None:
        weights = jnp.ones(n_isotopes)
    else:
        weights = jnp.asarray(weights)
    # Normalize weights
    weights = weights / weights.sum()

    @jax.jit
    def train_step(
        state: RadJAXTrainState,
        x: Array,
        y_list: Sequence[Array],
        sigma_list: Sequence[Optional[Array]],
        obs_inputs_list: Sequence[Dict[str, Any]],
    ):
        rng, dropout_key = jax.random.split(state.rng)

        def loss_with_params(params):
            # Forward pass through model (single temperature field)
            model_out = model.apply(
                {"params": params}, x, train=True, rngs={"dropout": dropout_key}
            )

            # Render all isotopes and compute weighted loss
            total_loss = 0.0
            losses_per_isotope = []
            preds_per_isotope = []

            for i, (obs_op, y_target, sigma, obs_inputs) in enumerate(
                zip(obs_operators, y_list, sigma_list, obs_inputs_list)
            ):
                # Render this isotope
                pred_obs = obs_op(model_out, **obs_inputs)

                # Compute loss for this isotope
                iso_loss = loss_fn(pred_obs, y_target, sigma)
                losses_per_isotope.append(iso_loss)
                preds_per_isotope.append(pred_obs)

                # Add weighted contribution
                total_loss += weights[i] * iso_loss

            aux = {
                "losses": jnp.array(losses_per_isotope),
                "preds": preds_per_isotope,
                "model_out": model_out,
            }
            return total_loss, aux

        (total_loss, aux), grads = jax.value_and_grad(
            loss_with_params, has_aux=True
        )(state.params)

        updates, new_opt_state = state.tx.update(grads, state.opt_state, state.params)
        new_params = optax.apply_updates(state.params, updates)

        new_state = state.replace(
            step=state.step + 1, params=new_params, opt_state=new_opt_state, rng=rng
        )

        # Build metrics dict
        metrics = {
            "chi2_total": total_loss,
            "chi2_weighted": total_loss,  # alias
        }
        # Add per-isotope metrics
        for i, iso_loss in enumerate(aux["losses"]):
            metrics[f"chi2_iso{i}"] = iso_loss

        return new_state, metrics

    return train_step


# parameter loaders
def _get_activation(name: str):
    name = (name or "silu").lower()
    table = {
        "relu": nn.relu,
        "silu": nn.silu,
        "swish": nn.silu,
        "tanh": nn.tanh,
        "sigmoid": nn.sigmoid,
        "identity": lambda x: x,
        "none":     lambda x: x,
        "linear":   lambda x: x,
    }
    if name not in table:
        raise ValueError(f"Unknown activation '{name}'. Valid: {list(table)}")
    return table[name]

def _infer_expected_input_dim(symmetry: Optional[str]) -> Optional[int]:
    """
    Map symmetry -> expected feature dim per sample.

    axisymmetric  : (r, z)        -> 2
    full3d        : (x, y, z)     -> 3
    none/unspecified: unknown     -> None (don't enforce)
    """
    if symmetry is None:
        return None
    s = symmetry.lower()
    if s in {"axisymmetric", "axisym", "rz", "r-z"}:
        return 2
    if s in {"full3d", "3d", "xyz"}:
        return 3
    return None  # unknown label -> don't enforce

def _to_scale_array(scale_cfg, dim: int):
    # allow scalar or list; coerce to jnp.array with shape (dim,)
    if isinstance(scale_cfg, (int, float)):
        return jnp.array([float(scale_cfg)] * dim, dtype=jnp.float32)
    arr = jnp.asarray(scale_cfg, dtype=jnp.float32)
    if arr.shape != (dim,):
        raise ValueError(f"pe.scale must be scalar or length-{dim}; got shape {tuple(arr.shape)}")
    return arr

def build_from_yaml(path: str):
    """
    Build ``(cfg, model, state)`` from a YAML file.

    Expects keys
    ------------
    cfg['model'] :
        {type, field, symmetry, input_dim, out_dim, hidden_dim, depth, skips,
         activation, dropout_rate, pe{num_frequencies, include_input, log_sampling, scale[, posenc_var]},
         out_activation, min_val, max_val, offset, [do_skip]}
    cfg['training'] :
        {learning_rate, weight_decay, seed, ...}
    cfg['data'] :
        {input_dim, ...}  (optional; we validate against model.symmetry)

    Raises
    ------
    ValueError
        If ``model.input_dim`` mismatches the dimensionality implied by ``model.symmetry``.
    """
    path = get_real_path(path)

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    m: Dict[str, Any] = cfg["model"]
    provided_dim = int(m["input_dim"])
    expected_dim = _infer_expected_input_dim(m.get("symmetry"))
    if expected_dim is not None and provided_dim != expected_dim:
        raise ValueError(
            f"model.input_dim={provided_dim} mismatches symmetry='{m.get('symmetry')}'. "
            f"Expected {expected_dim}."
        )

    # Positional encoding (allow per-dim scale)
    pe_cfg = dict(m.get("pe", {}))
    pe_cfg["scale"] = _to_scale_array(pe_cfg.get("scale", 1.0), provided_dim)
    # 'posenc_var' can exist in YAML; ignored here unless your PE uses it.
    pe = PositionalEncoding(
        num_frequencies=int(pe_cfg.get("num_frequencies", 3)),
        include_input=bool(pe_cfg.get("include_input", True)),
        log_sampling=bool(pe_cfg.get("log_sampling", True)),
        scale=pe_cfg["scale"],
    )

    # Common: output normalization params (wired directly into NeRFMLP)
    out_act = _get_activation(m.get("out_activation", "sigmoid"))
    min_val = float(m.get("min_val", 0.0))
    max_val = float(m.get("max_val", 1.0))
    offset  = float(m.get("offset", 0.0))

    # Handle skip indices or do_skip midpoint
    if "skips" in m and m["skips"]:
        skips = tuple(int(i) for i in m["skips"])
    elif m.get("do_skip", False):
        skips = (int(m["depth"]) // 2,)
    else:
        skips = ()

    # Build model
    if m["type"] == "NeRFMLP":
        model = NeRFMLP(
            out_dim=int(m.get("out_dim", 1)),
            hidden_dim=int(m["hidden_dim"]),
            depth=int(m["depth"]),
            skips=skips,
            pe=pe,
            activation=_get_activation(m.get("activation", "relu")),
            dropout_rate=float(m.get("dropout_rate", 0.0)),
            out_activation=out_act,
            min_val=min_val,
            max_val=max_val,
            offset=offset,
        )
    else:
        raise ValueError(f"Unknown model.type: {m['type']}")

    # Shape-only init batch
    example_inputs = jnp.zeros((8, provided_dim), dtype=jnp.float32)

    t = cfg["training"]

    num_steps = int(t["max_steps"])
    # Use the schedule from the neural temperature fits.
    lr = optax.polynomial_schedule(1e-4, 1e-6, power=1, transition_steps=num_steps)
    tx = optax.adam(lr)  # (no weight decay)

    state = create_train_state(
        model=model,
        example_inputs=example_inputs,
        learning_rate=float(t["learning_rate"]),
        weight_decay=float(t.get("weight_decay", 0.0)),
        seed=int(t.get("seed", 0)),
        tx=tx
    )
    return cfg, model, state


def print_config(cfg, title="Config", theme="github"):
    from rich.console import Console
    from rich.syntax import Syntax

    yaml_str = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    syntax = Syntax(yaml_str, "yaml", theme=theme, line_numbers=False)
    console = Console()
    console.rule(f"[bold blue]{title}")
    console.print(syntax)


def _slug(s: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in s).strip("-")

def _cfg_hash(cfg: dict) -> str:
    b = yaml.safe_dump(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha1(b).hexdigest()[:8]

def _git_info() -> str:
    try:
        root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        return f"repo: {root}\ncommit: {commit}\ndirty: {bool(dirty.strip())}"
    except Exception:
        return "git: unavailable"


def make_run_dirs(
    cfg: dict,
    data_path: str,
    params_path: str,
    obs_name: str,
    base: str | None = None,
    tag: str | None = None,
) -> Path:
    """
    Create run directory for a recovery/experiment.

    Priority for `base`:
      1) explicit `base` argument
      2) environment variable RADJAX_RUNS_DIR
      3) default: <radjax_root>/runs/

    Parameters
    ----------
    cfg : dict
        Model/training configuration (YAML dict).
    data_path : str
        Path to dataset (saved in manifest).
    params_path : str
        Path to parameter file (saved in manifest).
    obs_name : str
        Short name of observation (used in directory name).
    base : str or Path, optional
        Base directory for runs. If None, use env var or default.
    tag : str, optional
        Extra tag for the run (otherwise timestamp is used).

    Returns
    -------
    Path
        Path to created run root directory.
    """
    # --- resolve base directory ---
    if base is not None:
        base = Path(base)
    elif os.getenv("RADJAX_RUNS_DIR"):
        base = Path(os.environ["RADJAX_RUNS_DIR"])
    else:
        try:
            import radjax
            base = Path(radjax.__file__).resolve().parents[1] / "runs"
        except ImportError:
            base = Path.cwd() / "runs"

    # --- naming parts ---
    ds = _slug(obs_name)
    model = _slug(cfg["model"]["type"])
    sym = _slug(cfg["model"].get("symmetry", "axisym"))

    # stable short hash of config
    cfg_hash = _cfg_hash(cfg)
    stamp = tag or datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    root = base / ds / f"{model}-{sym}-{cfg_hash}" / stamp
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    (root / "tb").mkdir(parents=True, exist_ok=True)
    (root / "samples").mkdir(parents=True, exist_ok=True)

    # --- persist config & manifest ---
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # manifest: quick to grep / list
    manifest = {
        "dataset": obs_name,
        "data_path": data_path,
        "params_path": params_path,
        "model": cfg["model"]["type"],
        "symmetry": cfg["model"].get("symmetry", "axisym"),
        "hidden_dim": cfg["model"].get("hidden_dim"),
        "depth": cfg["model"].get("depth"),
        "skips": cfg["model"].get("skips"),
        "activation": cfg["model"].get("activation", "silu"),
        "pe": cfg["model"].get("pe", {}),
        "training": cfg["training"],
        "cfg_hash": cfg_hash,
        "created": stamp,
        "hostname": os.uname().nodename if hasattr(os, "uname") else "",
    }
    with open(root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # code snapshot
    with open(root / "code.txt", "w") as f:
        f.write(_git_info() + "\n")
    return root
