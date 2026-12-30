from models.ConditionOnlyTransolver import Model as ConditionOnlyTransolverModel
from models.DynamicTransolver import Model as DynamicTransolverModel
from models.DynamicTransolverV1Pre import Model as DynamicTransolverV1PreModel
from models.DynamicTransolverV1PreMask25 import Model as DynamicTransolverV1PreMask25Model
from models.DynamicTransolverV1_1 import Model as DynamicTransolverV1_1Model
from models.MSPTBaseline import Model as MSPTBaselineModel
from models.TemporalTransolver import Model as TemporalTransolverModel
from models.Transolver import Model as TransolverModel


def get_model(args):
    model_dict = {
        "Transolver": TransolverModel,
        "ConditionOnlyTransolver": ConditionOnlyTransolverModel,
        "DynamicTransolver": DynamicTransolverModel,
        "DynamicTransolverV1Pre": DynamicTransolverV1PreModel,
        "DynamicTransolverV1PreMask25": DynamicTransolverV1PreMask25Model,
        "DynamicTransolverV1_1": DynamicTransolverV1_1Model,
        "MSPTBaseline": MSPTBaselineModel,
        "TemporalTransolver": TemporalTransolverModel,
        # Paper / release alias for TemporalTransolver.
        "DynaSolver": TemporalTransolverModel,
    }
    if args.model not in model_dict:
        raise KeyError(
            f"Unknown model {args.model!r}; available: {sorted(model_dict)}"
        )
    return model_dict[args.model](args)
