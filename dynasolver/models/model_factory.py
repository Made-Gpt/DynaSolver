"""Model factory for DynaSolver (TemporalTransolver)."""

from models.TemporalTransolver import Model as TemporalTransolverModel

MODEL_REGISTRY = {
    "DynaSolver": TemporalTransolverModel,
    "TemporalTransolver": TemporalTransolverModel,
}


def get_model(args):
    name = getattr(args, "model", "DynaSolver")
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; expected one of {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](args)
