# Adding New Models

Quick guide for adding a new model to the playground.

## Steps

### 1. Add to models.yaml

```yaml
models:
  my-model:
    pip: "git+https://github.com/org/repo.git"  # or "package-name"
    description: "What it does"
    gpu_memory: "8GB"  # optional, for reference
```

### 2. Create the wrapper

Create `models/my_model.py`:

```python
from typing import Any, Dict, List
from PIL import Image
from models.base import BaseModel
from models import register_model


@register_model("my-model")  # Must match models.yaml key
class MyModel(BaseModel):

    def __init__(self):
        self.model = None

    @property
    def name(self) -> str:
        return "My-Model"

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        """
        Declare parameters for CLI discovery.
        These become kwargs in predict() and show up in './playground params'.
        """
        return [
            {
                "name": "style",
                "type": "str",
                "default": "default",
                "choices": ["default", "fast", "quality"],
                "description": "Processing style",
            },
            {
                "name": "enhance",
                "type": "bool",
                "default": False,
                "description": "Apply enhancement",
            },
            {
                "name": "strength",
                "type": "float",
                "default": 0.5,
                "description": "Effect strength (0-1)",
            },
        ]

    def load(self) -> None:
        """Load model weights. Called once when first request arrives."""
        from my_package import load_model
        self.model = load_model()

    def predict(
        self,
        image: Image.Image,
        style: str = "default",
        enhance: bool = False,
        strength: float = 0.5,
        **kwargs  # Always include for forward compatibility
    ) -> Any:
        """
        Run inference.

        Args match the 'parameters' property above.
        Return a dict - typically with base64 image and metadata.
        """
        import base64
        from io import BytesIO

        # Your inference logic
        result = self.model.process(image, style=style, enhance=enhance)

        # Encode output as base64
        buffer = BytesIO()
        result.save(buffer, format="PNG")
        result_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "output": result_b64,
            "width": result.width,
            "height": result.height,
            "params_used": {
                "style": style,
                "enhance": enhance,
                "strength": strength,
            }
        }
```

### 3. Register the model

Add import to `models/__init__.py`:

```python
from models import my_model  # Add this line
```

### 4. Rebuild base image

This pre-downloads packages and model weights (~15-20 min, but only needed once):

```bash
cd base && ./build.sh
```

### 5. Deploy

```bash
MODEL_NAME=my-model ./deploy.sh
```

### 6. Test

```bash
./playground run https://picsum.photos/400/300 --style quality --enhance
./playground params  # Should show your parameters
```

## Parameter Types

| Type | Example | CLI Usage |
|------|---------|-----------|
| `str` | `"default"` | `--style quality` |
| `str` with choices | `["a", "b"]` | `--mode a` |
| `bool` | `False` | `--enhance` (flag) |
| `int` | `512` | `--size 512` |
| `float` | `0.5` | `--strength 0.8` |

## Tips

- **Keep wrappers thin**: Just translate between the API and your model
- **Use lazy loading**: Load heavy imports inside `load()`, not at module level
- **Return consistent structure**: Always include `width`, `height`, `params_used`
- **Handle errors gracefully**: Let exceptions bubble up - server handles them
- **Test locally first**: `python -c "from models.my_model import MyModel; m = MyModel(); m.load()"`

## Non-Standard Models

Not all models fit the `BaseModel` / `@register_model` pattern. If your model has a different interface (e.g. multi-image input, custom output format), you can create a standalone wrapper without using the registry.

Example: `models/depth_splat.py` — takes multiple images + camera parameters and produces a PLY file instead of a single image prediction. It has its own endpoint (`/splat`) in `server.py` with separate lazy-loading globals.

## Switching Models

Once added, switch between models without rebuilding:

```bash
MODEL_NAME=depth-anything-3 ./deploy.sh
MODEL_NAME=my-model ./deploy.sh
MODEL_NAME=another-model ./deploy.sh
```

Each deploy takes ~30 seconds since packages are in the base image.
