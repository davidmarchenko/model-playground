# Model Registry
#
# Models self-register using the @register_model decorator.
# To add a new model, create a file in this directory and use the decorator.

from models.base import BaseModel

# Registry of all available models
MODELS: dict[str, type[BaseModel]] = {}


def register_model(name: str):
    """Decorator to register a model class"""
    def decorator(cls: type[BaseModel]):
        MODELS[name] = cls
        return cls
    return decorator


def get_model(name: str) -> BaseModel:
    """Get a model instance by name"""
    if name not in MODELS:
        available = ", ".join(sorted(MODELS.keys()))
        raise ValueError(f"Unknown model: '{name}'. Available models: {available}")
    return MODELS[name]()


def list_models() -> list[str]:
    """List all available model names"""
    return sorted(MODELS.keys())


# Import all model modules to trigger registration
# Add new imports here when adding models
from models import depth_anything_3
from models import ri3d
from models import mvcontrol
from models import sam3_seg
