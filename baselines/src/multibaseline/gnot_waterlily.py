"""Official GNOT (thu-ml/GNOT, ICML 2023) wired to the WaterLily persistent contract.

Upstream: ``vendor/gnot`` -- Hao et al., *GNOT: A General Neural Operator
Transformer for Operator Learning* (`arXiv:2302.14376
<https://arxiv.org/abs/2302.14376>`_).  The class used is ``models/mmgpt.py::GNOT``,
i.e. the multi-input variant the paper reports as its main model.

The vendor's interface, taken from its own loader (``data_utils.get_model``):

    GNOT(trunk_size=input_dim + theta_dim, branch_sizes=[...], output_size=out_dim,
         n_layers, n_hidden, n_head, attn_type, mlp_layers, act, space_dim,
         n_experts, n_inner)
    forward(g, u_p, inputs)

* ``g``     a *batched* DGL graph whose ``ndata['x']`` holds ``[coords | input
  function values]`` per node (the first ``space_dim`` columns are the
  coordinates -- GNOT slices ``pos = x[:, :, 0:space_dim]``);
* ``u_p``   ``[B, theta_dim]`` global parameters;
* ``inputs`` a ``MultipleTensors`` of branch functions, each ``[B, N_i, f_i]``.

The vendored "FNO-style" dataset in the same repo is the closest match to our
setting -- the input function lives on the *same* mesh as the queries -- and it
sets ``u_p = zeros([1])`` with the branch function being the field itself.  We do
exactly that: nodes carry ``[coords(3) | features(16)]``, ``u_p`` is a single
zero, and the 16-channel feature field is passed as one branch function.

``forward`` returns the concatenation of all graphs' node outputs, i.e.
``[B*N, out_dim]``; the adapter reshapes that back to ``[B, N, out_dim]`` so the
rest of the pipeline is unchanged.  Output is the absolute next field, which is
what the vendor trains against; ``residual=True`` is the documented ablation.

Note: the vendored files use *absolute* imports (``from utils import ...``,
``from models.mlp import ...``) and need ``dgl``, so they are loaded through
temporary ``sys.modules`` aliases that are removed again -- the vendor cannot
shadow this project's own modules.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order

VENDOR_ROOT = Path(__file__).resolve().parents[2] / "vendor" / "gnot"

#: Defaults from the vendor's own ``args.py``.
DEFAULT_HYPERPARAMS = dict(
    n_hidden=64,
    n_layers=3,
    n_head=1,
    mlp_layers=3,
    attn_type="linear",
    n_experts=1,
    n_inner=4,
    act="gelu",
    ffn_dropout=0.0,
    attn_dropout=0.0,
)
#: ``data_utils.FNODataset`` uses a single scalar global parameter set to zero.
THETA_DIM = 1


def _module_from_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_dgl_shim() -> None:
    """Provide the five DGL calls the vendored GNOT actually uses.

    DGL is only a *graph container* here -- ``dgl.graph`` to build, ``dgl.batch``
    / ``dgl.unbatch`` to move between per-sample and batched views, ``ndata`` to
    attach node features and ``batch_num_nodes`` to slice the padded output.  No
    DGL kernel is ever executed, so a duck-typed container is exactly equivalent.
    That matters because the official wheels are pinned per torch build
    (``dgl 2.1`` bundles ``libgraphbolt_pytorch_2.1.0.so``, not ``..._2.10.0``),
    so installing DGL can fail on a newer torch for reasons unrelated to us.
    """
    try:
        import dgl  # noqa: F401

        dgl.DGLGraph  # noqa: B018
        print(
            f"GNOT: dgl backend = real ({getattr(dgl, '__version__', 'unknown')})",
            file=sys.stderr,
            flush=True,
        )
        return
    except Exception:  # noqa: BLE001 - missing package or mismatched graphbolt
        pass

    # Recorded on the first construction so every training log states which
    # container the run actually used (reproducibility note for the paper).
    print(
        "GNOT: dgl backend = duck-typed shim (no dgl kernel is executed)",
        file=sys.stderr,
        flush=True,
    )
    module = types.ModuleType("dgl")

    class _Graph:
        def __init__(self, num_nodes: int):
            self.ndata: dict[str, torch.Tensor] = {}
            self.num_nodes = int(num_nodes)

        def number_of_nodes(self) -> int:
            return self.num_nodes

    class _BatchedGraph:
        def __init__(self, graphs):
            self.graphs = list(graphs)

        def batch_num_nodes(self):
            return torch.tensor(
                [graph.num_nodes for graph in self.graphs], dtype=torch.long
            )

    def graph(edge_tuple, num_nodes: int, device=None, **_kwargs):
        return _Graph(num_nodes)

    def batch(graphs, **_kwargs):
        return _BatchedGraph(graphs)

    def unbatch(batched, **_kwargs):
        return list(batched.graphs)

    module.DGLGraph = _Graph
    module.graph = graph
    module.batch = batch
    module.unbatch = unbatch
    sys.modules["dgl"] = module


def _load_vendor_gnot():
    """Import ``models.mmgpt.GNOT`` and ``MultipleTensors`` without leaking names."""
    root = VENDOR_ROOT
    if not root.is_dir():
        raise ImportError(f"vendored GNOT sources are missing at {root}")
    _install_dgl_shim()

    names = ("utils", "models", "models.mlp")
    previous = {name: sys.modules.get(name) for name in names}
    try:
        utils_module = _module_from_file("utils", root / "utils.py")
        models_package = types.ModuleType("models")
        models_package.__path__ = [str(root / "models")]
        sys.modules["models"] = models_package
        _module_from_file("models.mlp", root / "models" / "mlp.py")
        mmgpt_module = _module_from_file("models.mmgpt", root / "models" / "mmgpt.py")
        gnot_class = mmgpt_module.GNOT
        multiple_tensors = utils_module.MultipleTensors
    finally:
        for name, previous_module in previous.items():
            if previous_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_module
    return gnot_class, multiple_tensors


class WaterLilyGNOT(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "gnot"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        state_dim: int = 4,
        feature_dim: int = 16,
        output_dim: int = 4,
        space_dim: int = 3,
        residual: bool = False,
        check_axis_order: bool = True,
        **hyperparams,
    ) -> None:
        super().__init__()
        settings = dict(DEFAULT_HYPERPARAMS)
        settings.update(hyperparams)
        self.grid = tuple(int(v) for v in grid)
        self.state_dim = int(state_dim)
        self.feature_dim = int(feature_dim)
        self.output_dim = int(output_dim)
        self.space_dim = int(space_dim)
        self.residual = bool(residual)
        self.model_name = "gnot_res" if self.residual else "gnot"
        self.mesh_shape = self.grid
        self._checked = not bool(check_axis_order)

        gnot_class, multiple_tensors = _load_vendor_gnot()
        self._MultipleTensors = multiple_tensors
        # trunk reads [coords | features] plus the broadcast global parameters.
        trunk_size = self.space_dim + self.feature_dim + THETA_DIM
        self.backbone = gnot_class(
            trunk_size=trunk_size,
            branch_sizes=[self.feature_dim],
            output_size=self.output_dim,
            space_dim=self.space_dim,
            **settings,
        )

    def _assert_axis_order(self, features: torch.Tensor) -> None:
        assert_lattice_axis_order(features, self.grid)
        self._checked = True

    def forward(
        self,
        query_xyz: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        """``features`` [B,N,C] or [N,C]; ``query_xyz`` [B,N,3] or [N,3]."""
        if features is None:
            raise ValueError("WaterLilyGNOT needs the query-family feature vector")
        squeeze = features.ndim == 2
        fx = features.unsqueeze(0) if squeeze else features
        batch, points, channels = fx.shape
        if channels != self.feature_dim:
            raise ValueError(
                f"expected {self.feature_dim} feature channels, got {channels}"
            )
        if int(torch.tensor(self.grid).prod()) != points:
            raise ValueError(f"expected {self.grid} points, got {points}")
        if not self._checked:
            self._assert_axis_order(fx)
        if query_xyz is None:
            raise ValueError("GNOT needs the node coordinates")
        xyz = query_xyz.unsqueeze(0) if query_xyz.ndim == 2 else query_xyz
        if xyz.shape[:2] != (batch, points):
            raise ValueError(
                f"coordinate batch {tuple(xyz.shape)} does not match features "
                f"{(batch, points, channels)}"
            )

        import dgl  # noqa: PLC0415  (already validated in _load_vendor_gnot)

        nodes = torch.cat((xyz, fx), dim=-1)  # [B, N, space_dim + C]
        empty = torch.empty(0, dtype=torch.long, device=nodes.device)
        graphs = []
        for index in range(batch):
            graph = dgl.graph((empty, empty), num_nodes=points, device=nodes.device)
            graph.ndata["x"] = nodes[index]
            graphs.append(graph)
        batched = dgl.batch(graphs)

        global_params = torch.zeros(
            batch, THETA_DIM, dtype=nodes.dtype, device=nodes.device
        )
        branch = self._MultipleTensors([fx])
        prediction = self.backbone(batched, global_params, branch)
        result = prediction.reshape(batch, points, self.output_dim)
        if self.residual:
            result = result + fx[..., : self.output_dim]
        return result[0] if squeeze else result


def build_official_gnot_waterlily(**overrides) -> nn.Module:
    """Vendor GNOT (multi-input variant) sized for our feature contract."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "feature_dim": 16,
        "output_dim": 4,
        "residual": False,
    }
    kwargs.update(overrides)
    return WaterLilyGNOT(**kwargs)
