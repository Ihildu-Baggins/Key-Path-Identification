from .sae import Sae

__all__ = ["Sae"]

# Optional exports (avoid importing heavy deps unless needed)
try:  # pragma: no cover
    from .config import SaeConfig, TrainConfig

    __all__ += ["SaeConfig", "TrainConfig"]
except ModuleNotFoundError:
    pass

try:  # pragma: no cover
    from .trainer import SaeTrainer

    __all__ += ["SaeTrainer"]
except ModuleNotFoundError:
    pass
