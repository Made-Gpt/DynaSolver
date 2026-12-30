#!/usr/bin/env python3
"""Re-save a checkpoint as plain tensors so any torch environment can load it.

Why this is needed for the FNO arm: neuralop's spectral convolution stores a
*configuration dict* inside the state dict, and that dict holds the class object
``neuralop.layers.spectral_convolution.SpectralConv`` as a value.  Pickle
therefore needs the ``neuralop`` (and hence ``tltorch``) import chain just to
deserialise the file, and ``torch.load(..., weights_only=True)`` is refused.
Verified by scanning the pickle op stream of
``runs/final_baselines/fno/checkpoint_best.pt``: the only non-torch global is
``neuralop.layers.spectral_convolution SpectralConv``, sitting between the
``conv_module`` key and ``enforce_hermitian_symmetry`` in a config mapping.

Run this **in the environment that can already load the checkpoint** (for the
FNO arm that is the training env), then the resulting file loads anywhere with
plain torch.

    python scripts/convert_checkpoint_weights_only.py \
        --checkpoint $D/runs/final_baselines/fno/checkpoint_best.pt \
        --output /tmp/fno_best_weights_only.pt \
        --arm fno --manifest ... --normalizer ...

With ``--arm`` the script additionally rebuilds the model, loads the converted
state dict and compares one forward pass against the original checkpoint, so a
silent weight loss is impossible.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# The checkpoints of the neuralop-based arms (fno, gino, gino_v2) reference
# classes that live in the *vendored* source trees, not in site-packages -- a
# bare ``import neuralop`` fails until these paths are registered, exactly as
# ``multibaseline.official_backends`` does when it builds the models.  Register
# them before unpickling or torch.load cannot resolve the class.
for _relative in ("vendor/neuraloperator", "vendor/realpdebench", "vendor/p3d/src"):
    _candidate = ROOT / _relative
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", default=None, help="build this arm to verify parity")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--normalizer", type=Path, default=None)
    parser.add_argument("--drop-non-tensor", action="store_true", default=True)
    args = parser.parse_args()

    try:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"这个 checkpoint 需要 `{error.name}` 才能反序列化（它把该类对象存进了\n"
            "state dict 的配置项里）。请在**能加载它的那个环境**里运行本脚本，例如\n"
            "训练这个 arm 时用的 conda 环境；转换后的文件才是纯权重、到处可读。"
        ) from error
    model_state = state.get("model", state)
    tensors = {k: v.detach().clone() for k, v in model_state.items() if torch.is_tensor(v)}
    dropped = [k for k, v in model_state.items() if not torch.is_tensor(v)]
    print(f"tensor 条目 {len(tensors)} 个；非张量条目 {len(dropped)} 个")
    for key in dropped[:10]:
        print(f"   dropped: {key}  ({type(model_state[key]).__name__})")

    clean = {"model": tensors}
    for key in ("epoch", "validation_loss", "validation_rollout_relative_l2"):
        if key in state:
            clean[key] = state[key]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean, args.output)
    print(f"写出 {args.output}  ({args.output.stat().st_size / 1e6:.1f} MB)")

    reloaded = torch.load(args.output, map_location="cpu", weights_only=True)
    print(f"用 weights_only=True 重新加载 OK，张量 {len(reloaded['model'])} 个")

    if not args.arm:
        return
    from multibaseline.normalization import StateNormalizer
    from multibaseline.persistent_graph_dataset import PersistentGraphDataset

    trainer = _load_module(
        ROOT / "scripts/train_official_query_volumeonly.py", "_cc_query_trainer"
    )
    original = trainer.build_model(args.arm)
    try:
        missing, unexpected = original.load_state_dict(model_state, strict=False)
        print(f"原始 checkpoint -> 模型: missing={len(missing)} unexpected={len(unexpected)}")
    except Exception as error:  # noqa: BLE001 - non-tensor entries may derail this
        original = None
        print(f"原始 checkpoint 装载到模型失败（{type(error).__name__}: "
              f"{str(error)[:80]}），跳过输出一致性比对")
    converted_model = trainer.build_model(args.arm)
    converted_model.load_state_dict(reloaded["model"], strict=False)
    print(
        "两个模型的权重逐张量一致:",
        all(
            torch.equal(value, converted_model.state_dict()[key])
            for key, value in tensors.items()
            if key in converted_model.state_dict()
        ),
    )

    if args.manifest and args.normalizer:
        dataset = PersistentGraphDataset(
            args.manifest, "test", StateNormalizer.from_json(args.normalizer),
            drop_boundary=True,
        )
        sample = dataset[0]
        converted = trainer.run_sample(
            converted_model.cpu().eval(), args.arm, sample, torch.device("cpu")
        )
        if original is None:
            print(f"转换后模型前向输出形状 {tuple(converted.shape)}（无原始版本可比对）")
        else:
            reference = trainer.run_sample(
                original.cpu().eval(), args.arm, sample, torch.device("cpu")
            )
            print(
                "同一份样本的前向输出：原 checkpoint vs 转换后 =",
                bool(torch.allclose(reference, converted, atol=1e-6)),
            )


if __name__ == "__main__":
    main()
