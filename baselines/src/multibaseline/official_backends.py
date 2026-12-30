"""Official vendor model constructors for the rich 32^3 contract.

The constructors in this module use vendor defaults/configuration verbatim
where a standalone 3D model exists. They do not edit vendor files. A backend
whose public source is only a benchmark-specific 1D/2D script is rejected
explicitly instead of being silently rewritten as a new model.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .new_baselines import build_abupt, build_linearno, build_mspt


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor"


class OfficialBackendUnavailable(RuntimeError):
    """Raised when an official source cannot be constructed under its contract."""


def _prepend_sys_path(path: Path) -> None:
    value = str(path.resolve())
    if value not in sys.path:
        sys.path.insert(0, value)


def _import_physgto_task2() -> type[nn.Module]:
    model_dir = VENDOR / "physgto" / "code" / "task2" / "src" / "model"
    package_name = "physgto_official_task2"
    package_spec = importlib.util.spec_from_file_location(
        package_name,
        model_dir / "__init__.py",
        submodule_search_locations=[str(model_dir)],
    )
    if package_spec is None:
        raise OfficialBackendUnavailable("cannot create PhysGTO task-2 package spec")
    package = importlib.util.module_from_spec(package_spec)
    package.__path__ = [str(model_dir)]
    sys.modules[package_name] = package
    module_name = package_name + ".PhysGTO"
    module_spec = importlib.util.spec_from_file_location(module_name, model_dir / "PhysGTO.py")
    if module_spec is None or module_spec.loader is None:
        raise OfficialBackendUnavailable("cannot create PhysGTO task-2 module spec")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(
            f"PhysGTO task-2 dependency is unavailable: {error.name}"
        ) from error
    return module.Model


def build_official_physgto_task2(
    *,
    state_dim: int = 4,
    condition_dim: int = 7,
    **overrides: Any,
) -> nn.Module:
    """Build PhysGTO task-2 with its official 128/4/128/4-block recipe.

    Geometry and condition dimensions are the only contract adaptations:
    G1/WaterLily uses 3D positions, four state channels and seven condition
    channels. The PhysGTO encoder/mixer/decoder widths remain official.
    """
    model_type = _import_physgto_task2()
    kwargs = {
        "space_size": 3,
        "pos_enc_dim": 7,
        "cond_dim": condition_dim,
        "N_block": 4,
        "in_dim": state_dim,
        "out_dim": state_dim,
        "enc_dim": 128,
        "n_head": 4,
        "n_token": 128,
    }
    kwargs.update(overrides)
    return model_type(**kwargs)


def build_official_gino(
    *,
    in_channels: int = 9,
    out_channels: int = 4,
    use_open3d: bool = True,
    use_torch_scatter: bool = True,
    **overrides: Any,
) -> nn.Module:
    """Build the neuraloperator GINO small-3D recipe with adapted channels."""
    _prepend_sys_path(VENDOR / "neuraloperator")
    try:
        model_type = importlib.import_module("neuralop.models").GINO
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(f"GINO dependency is unavailable: {error.name}") from error
    kwargs = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "gno_coord_dim": 3,
        "in_gno_radius": 0.033,
        "out_gno_radius": 0.033,
        "in_gno_transform_type": "linear",
        "out_gno_transform_type": "linear",
        # The vendor linear GNO multiplies its kernel output by f_y, so its
        # output width must match the canonical input feature width.
        "fno_in_channels": in_channels,
        "fno_n_modes": (16, 16, 16),
        "fno_hidden_channels": 64,
        "fno_n_layers": 4,
        "fno_norm": "instance_norm",
        "fno_factorization": "tucker",
        "fno_rank": 0.4,
        "fno_channel_mlp_expansion": 1.0,
        "fno_resolution_scaling_factor": 1,
        "in_gno_channel_mlp_hidden_layers": [80, 80, 80],
        "out_gno_channel_mlp_hidden_layers": [512, 256],
        "gno_use_open3d": use_open3d,
        "gno_use_torch_scatter": use_torch_scatter,
    }
    kwargs.update(overrides)
    return model_type(**kwargs)


def build_official_deeponet(
    *,
    input_channels: int = 9,
    output_channels: int = 4,
    p: int = 128,
    dropout_rate: float = 0.1,
    device: str = "cuda",
    shape_in: tuple[int, int, int, int] | None = None,
    shape_out: tuple[int, int, int, int] | None = None,
) -> nn.Module:
    """Build the checked-in RealPDEBench 3-D CNN DeepONet recipe.

    The vendor branch uses ``AdaptiveAvgPool3d((1, 4, 4))`` and a shape-agnostic
    output reshape, so ``shape_in``/``shape_out`` can carry this project's
    ``(18, 18, 36)`` lattice (no padding).  ``None`` keeps the original 32^3
    recipe used by the older rich-grid experiments.
    """
    _prepend_sys_path(VENDOR / "realpdebench")
    try:
        model_type = importlib.import_module("realpdebench.model.deeponet").DeepONet
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(
            f"RealPDEBench DeepONet dependency is unavailable: {error.name}"
        ) from error
    if shape_in is None:
        shape_in = (32, 32, 32, input_channels)
    if shape_out is None:
        shape_out = (32, 32, 32, output_channels)
    return model_type(
        shape_in=shape_in,
        shape_out=shape_out,
        input_channels=input_channels,
        output_channels=output_channels,
        p=p,
        dropout_rate=dropout_rate,
        device=device,
    )


def build_official_fno3d(
    *,
    in_channels: int = 9,
    out_channels: int = 4,
    **overrides: Any,
) -> nn.Module:
    """Build NeuralOperator's official ``FNO_Medium3d`` recipe.

    ``FNO_Medium3d`` is the vendor's standalone 3-D reference recipe:
    32 Fourier modes per axis, width 64, four Fourier layers and projection
    ratio 4. Only the channel counts are changed for the rich CFD contract.
    """
    _prepend_sys_path(VENDOR / "neuraloperator")
    try:
        model_type = importlib.import_module("neuralop.models").FNO
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(f"FNO dependency is unavailable: {error.name}") from error
    kwargs = {
        "n_modes": (32, 32, 32),
        "in_channels": in_channels,
        "out_channels": out_channels,
        "hidden_channels": 64,
        "n_layers": 4,
        "lifting_channel_ratio": 2,
        "projection_channel_ratio": 4,
        "positional_embedding": "grid",
        "use_channel_mlp": True,
        "channel_mlp_expansion": 0.5,
        "fno_skip": "linear",
        "implementation": "factorized",
        "factorization": None,
        "domain_padding": None,
    }
    kwargs.update(overrides)
    return model_type(**kwargs)


def build_official_unet3d(
    *,
    input_channels: int = 9,
    output_channels: int = 4,
    dim: int = 32,
    dim_mults: tuple[int, ...] = (1, 2, 4),
    in_time: int = 32,
    out_time: int = 32,
) -> nn.Module:
    """Build the checked-in RealPDEBench Unet3d grid model.

    ``in_time``/``out_time`` are **not** hyperparameters of the network: the
    vendor's own loader sets them from the data shape
    (``in_time=input_shape[0]``, ``out_time=output_shape[0]``) and they size the
    temporal relative-position bias.  They used to be hardcoded to 32 here,
    which is only correct for the retired 32^3 rich-grid experiments.

    The tensor layout is ``[batch, t, x, y, channels]``; note that the vendor's
    ``Downsample``/``Upsample`` are ``Conv3d(..., kernel=(1,4,4), stride=(1,2,2),
    padding=(0,1,1))``, i.e. only the last two axes are ever resampled, so only
    ``x``/``y`` must be divisible by ``prod(dim_mults[:-1])``.
    """
    _prepend_sys_path(VENDOR / "realpdebench")
    try:
        model_type = importlib.import_module("realpdebench.model.unet").Unet3d
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(
            f"RealPDEBench Unet3d dependency is unavailable: {error.name}"
        ) from error
    return model_type(
        dim=dim,
        out_channels=output_channels,
        dim_mults=dim_mults,
        channels=input_channels,
        in_time=int(in_time),
        out_time=int(out_time),
    )


def build_official_cno3d(
    *,
    in_dim: int = 16,
    out_dim: int = 4,
    in_size: int = 36,
    N_layers: int = 3,
    **overrides: Any,
) -> nn.Module:
    """Build the checked-in RealPDEBench ``CNO3d`` (Convolutional Neural Operator).

    Defaults come from the release's own ``configs/controlled_cylinder/cno.yaml``:
    ``N_layers=3, N_res=1, N_res_neck=8, channel_multiplier=32, conv_kernel=3,
    cutoff_den=2.0001, filter_size=6, lrelu_upsampling=2, half_width_mult=0.8,
    radial=False, batch_norm=True, latent_lift_proj_dim=64, add_inv=True``.
    ``load_model.py`` passes ``in_size=input_shape[2]``.

    Input convention (from the vendor's own forward): ``[B, T, H, W, C]``, and it
    permutes to ``[B, C, T, H, W]`` whenever ``C < T``.  Verified on our lattice:
    ``[1, 18, 18, 36, 16] -> (1, 18, 18, 36, 4)``, i.e. **no padding is needed**
    even though the domain is not cubic -- ``in_size`` only shapes the spectral
    filter, the convolutions themselves are size-agnostic.
    """
    _prepend_sys_path(VENDOR / "realpdebench")
    try:
        model_type = importlib.import_module("realpdebench.model.cno").CNO3d
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(f"CNO3d dependency is unavailable: {error.name}") from error
    kwargs = {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "in_size": in_size,
        "N_layers": N_layers,
        "N_res": 1,
        "N_res_neck": 8,
        "channel_multiplier": 32,
        "conv_kernel": 3,
        "cutoff_den": 2.0001,
        "filter_size": 6,
        "lrelu_upsampling": 2,
        "half_width_mult": 0.8,
        "radial": False,
        "batch_norm": True,
        "out_size": 1,
        "expand_input": False,
        "latent_lift_proj_dim": 64,
        "add_inv": True,
        "activation": "LeakyReLU",
    }
    kwargs.update(overrides)
    return model_type(**kwargs)


def build_official_uno3d(
    *,
    in_channels: int = 16,
    out_channels: int = 4,
    hidden_channels: int = 64,
    n_layers: int = 5,
    **overrides: Any,
) -> nn.Module:
    """Build neuraloperator's ``UNO`` (U-shaped Neural Operator, ICML 2022).

    This is the operator-learning family's U-Net: a U-shaped stack of Fourier
    layers with horizontal skip connections, i.e. exactly the "newer relative"
    of a plain U-Net.  The structural arguments follow the configuration given in
    the vendor's own test suite (``models/tests/test_uno.py``), lifted from 2-D
    to 3-D:

        uno_out_channels  = [32, 64, 64, 64, 32]
        uno_n_modes       = [[5, 5, 5]] * 5
        uno_scalings      = [[1,1,1], [0.5,0.5,0.5], [1,1,1], [1,1,1], [2,2,2]]
        horizontal_skips  = {4: 0, 3: 1}

    ``hidden_channels=64`` is the vendor's documented starting point.
    """
    _prepend_sys_path(VENDOR / "neuraloperator")
    try:
        model_type = importlib.import_module("neuralop.models").UNO
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(f"UNO dependency is unavailable: {error.name}") from error
    kwargs = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "hidden_channels": hidden_channels,
        "n_layers": n_layers,
        "lifting_channels": 256,
        "projection_channels": 256,
        "positional_embedding": "grid",
        "uno_out_channels": [32, 64, 64, 64, 32],
        "uno_n_modes": [[5, 5, 5]] * 5,
        "uno_scalings": [
            [1, 1, 1], [0.5, 0.5, 0.5], [1, 1, 1], [1, 1, 1], [2, 2, 2],
        ],
        "horizontal_skips_map": {4: 0, 3: 1},
        # The U-shape narrows 64 -> 32 on the way down, and the vendor's default
        # channel-MLP skip ("soft-gating") requires equal widths; "linear" is the
        # projection option and matches the horizontal-skip default.
        "channel_mlp_skip": "linear",
        "horizontal_skip": "linear",
    }
    kwargs.update(overrides)
    return model_type(**kwargs)


def build_official_mwt3d(
    *,
    shape_in: tuple[int, int, int, int],
    shape_out: tuple[int, int, int, int],
    k: int = 3,
    alpha: int = 5,
    c: int = 4,
    nCZ: int = 4,
    L: int = 0,
    base: str = "legendre",
) -> nn.Module:
    """Build the checked-in RealPDEBench ``MWT3d`` (multiwavelet transformer).

    Defaults come from the release's own ``configs/controlled_cylinder/mwt.yaml``
    (``k=3, alpha=5, c=4, nCZ=4, L=0, base="legendre"``).  ``load_model.py``
    instantiates it as ``MWT3d(shape_in=input.shape, shape_out=target.shape)``
    with tensors laid out ``[T, H, W, C]``, so the same convention is used here.

    The multiwavelet decomposition splits the *first two* axes by even/odd
    strides for ``floor(log2(Nx))`` levels, so both of them must be powers of two
    -- hence the caller pads rather than trimming the lattice.
    """
    _prepend_sys_path(VENDOR / "realpdebench")
    try:
        model_type = importlib.import_module(
            "realpdebench.model.MWT_libs.models"
        ).MWT3d
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(
            f"RealPDEBench MWT dependency is unavailable: {error.name}"
        ) from error
    return model_type(
        k=int(k),
        alpha=int(alpha),
        c=int(c),
        nCZ=int(nCZ),
        L=int(L),
        base=str(base),
        shape_in=tuple(int(v) for v in shape_in),
        shape_out=tuple(int(v) for v in shape_out),
    )


def build_official_gaot3d(
    config_path: str | Path = VENDOR / "gaot-3d" / "config" / "examples" / "drivaernet" / "pressure.yaml",
    *,
    input_channels: int = 9,
    output_channels: int = 4,
) -> nn.Module:
    """Build GAOT-3D from the checked-in DrivAerNet++ official YAML."""
    try:
        from omegaconf import OmegaConf
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable("GAOT-3D requires omegaconf") from error
    _prepend_sys_path(VENDOR / "gaot-3d")
    try:
        module = importlib.import_module("src.model.gaot_3d")
        magno_types = importlib.import_module("src.model.layers.magno")
        attn_types = importlib.import_module("src.model.layers.attn")
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(f"GAOT-3D dependency is unavailable: {error.name}") from error
    config = OmegaConf.load(str(config_path))
    model_cfg = config.model
    args = model_cfg.args
    magno_config = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(magno_types.MAGNOConfig()), args.magno)
    )
    transformer_config = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(attn_types.TransformerConfig()), args.transformer
        )
    )
    # Canonical rich sequences do not ship GAOT's dataset-specific
    # precomputed bipartite edges. Let the official vendor neighbor-search
    # implementation construct them from pos/c at runtime.
    magno_config.precompute_edges = False
    return module.GAOT3D(
        input_size=input_channels,
        output_size=output_channels,
        magno_config=magno_config,
        attn_config=transformer_config,
        latent_tokens=tuple(args.latent_tokens),
    )


def build_official_dpot3d(**kwargs: Any) -> nn.Module:
    """Build vendor DPOTNet3D; all architecture arguments must be explicit.

    DPOTNet3D has no single canonical 32^3 four-channel config in the vendor
    repository. Requiring explicit arguments prevents silently changing its
    published benchmark recipe.
    """
    if not kwargs:
        raise OfficialBackendUnavailable(
            "DPOTNet3D requires an explicit vendor benchmark configuration; none is canonical for G1"
        )
    _prepend_sys_path(VENDOR / "dpot")
    try:
        model_type = importlib.import_module("models.dpot3d").DPOTNet3D
    except ModuleNotFoundError as error:
        raise OfficialBackendUnavailable(f"DPOT dependency is unavailable: {error.name}") from error
    return model_type(**kwargs)


def build_official_mamba_no(**_: Any) -> nn.Module:
    raise OfficialBackendUnavailable(
        "vendor MambaNO exposes a 2D convolutional benchmark model; it cannot be called as an official 3D 32^3 model"
    )


def build_official_lno3d(**_: Any) -> nn.Module:
    raise OfficialBackendUnavailable(
        "vendor LNO 3D example is benchmark-specific, uses global coordinate tensors, and outputs one scalar channel"
    )


def build_official_upt(**_: Any) -> nn.Module:
    raise OfficialBackendUnavailable(
        "UPT is a config-driven composite runtime; construct it through its official training entry after the WaterLily dataset adapter is registered"
    )


def build_official_backend(name: str, **kwargs: Any) -> nn.Module:
    """Construct a registered official backend with an explicit dispatch.

    This function intentionally has no fallback model. A missing dependency,
    missing official 3-D contract, or missing model-specific configuration is
    surfaced as ``OfficialBackendUnavailable``.
    """
    builders = {
        "deeponet_official": build_official_deeponet,
        "unet_official": build_official_unet3d,
        "physgto": build_official_physgto_task2,
        "gino": build_official_gino,
        "fno": build_official_fno3d,
        "gaot3d": build_official_gaot3d,
        "dpot": build_official_dpot3d,
        "mamba_neural_operator": build_official_mamba_no,
        "lno": build_official_lno3d,
        "upt": build_official_upt,
        "linearno": build_linearno,
        "mspt": build_mspt,
        "ab_upt": build_abupt,
    }
    try:
        builder = builders[name]
    except KeyError as error:
        raise ValueError(f"no official backend builder registered for {name}") from error
    return builder(**kwargs)


def official_backend_status() -> dict[str, dict[str, str]]:
    return {
        "deeponet_official": {"status": "source_ready", "config": "RealPDEBench 3D CNN branch, p=128, output_net"},
        "physgto": {"status": "source_ready", "config": "task2 official 128/4/128/4-block recipe"},
        "gino": {"status": "source_ready", "config": "GINO_Small3d defaults with 4-channel output"},
        "fno": {"status": "source_ready", "config": "FNO_Medium3d: modes=32^3, width=64, layers=4"},
        "gaot3d": {"status": "source_ready", "config": "checked-in drivaernet/pressure.yaml"},
        "dpot": {"status": "explicit_config_required", "config": "no canonical G1 32^3 vendor recipe"},
        "mamba_neural_operator": {"status": "blocked", "config": "vendor model is 2D"},
        "lno": {"status": "blocked", "config": "vendor 3D example is scalar and global-state bound"},
        "upt": {"status": "official_runtime_required", "config": "config-driven composite"},
        "linearno": {"status": "source_ready", "config": "official 8-layer LinearNO, 256 hidden, 8 heads, 32 slices"},
        "mspt": {"status": "source_ready", "config": "official unstructured MSPT, 5 blocks, 256 hidden, 32 supernodes"},
        "ab_upt": {"status": "source_ready_transient_input_extension_required", "config": "official anchored-branched backbone, 4-channel volume head"},
        "mus_gnn": {"status": "official_source_contract_required", "config": "never locally reimplement"},
    }
