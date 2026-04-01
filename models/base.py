from abc import ABC, abstractmethod
from typing import Any, Dict, List
from PIL import Image


class BaseModel(ABC):
    """Base class for all models. Implement this to add a new model."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights. Called once on startup."""
        pass

    @abstractmethod
    def predict(self, image: Image.Image, **kwargs) -> Any:
        """Run inference on an image. Return format depends on model."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name for logging."""
        pass

    @property
    def description(self) -> str:
        """
        One-line description of what this model does.
        Override in subclass.
        """
        return "No description available."

    @property
    def detailed_description(self) -> str:
        """
        Detailed explanation of the model for agents.
        Include: what it does, how it works, input/output format.
        Override in subclass.
        """
        return self.description

    @property
    def use_cases(self) -> List[Dict[str, str]]:
        """
        List of use cases with examples.
        Each use case is a dict with:
            - title: Short title (e.g., "3D Scene Reconstruction")
            - description: When/why to use this
            - example_prompt: Example user request that fits this use case

        Override in subclass.
        """
        return []

    @property
    def parameter_guide(self) -> List[Dict[str, Any]]:
        """
        Detailed guide for each parameter explaining practical effects.
        Each entry is a dict with:
            - name: Parameter name (matches parameters list)
            - technical: Technical explanation of what it does
            - practical: How it manifests in outputs / when to use it
            - recommendations: Tips for common scenarios

        Override in subclass.
        """
        return []

    @property
    def output_guide(self) -> Dict[str, Any]:
        """
        Guide to interpreting the model's output.
        Dict with:
            - format: Description of output format
            - fields: Dict of field_name -> description
            - interpretation: How to interpret values
            - tips: Tips for working with the output

        Override in subclass.
        """
        return {}

    @property
    def limitations(self) -> List[str]:
        """
        Known limitations of the model.
        Override in subclass.
        """
        return []

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        """
        Declare model parameters for CLI discovery.

        Override this in your model to declare available parameters.
        Each parameter is a dict with:
            - name: Parameter name (required)
            - type: "str", "int", "bool", "float" (required)
            - default: Default value (required)
            - description: Help text (required)
            - choices: List of valid values (optional, for str type)

        Example:
            return [
                {"name": "colormap", "type": "str", "default": "gray",
                 "choices": ["gray", "plasma", "viridis"], "description": "Color scheme"},
                {"name": "invert", "type": "bool", "default": False,
                 "description": "Invert depth values"},
            ]
        """
        return []

    def get_full_guide(self) -> Dict[str, Any]:
        """
        Get the complete model guide for agents.
        Returns all documentation in a structured format.
        """
        return {
            "name": self.name,
            "description": self.description,
            "detailed_description": self.detailed_description,
            "use_cases": self.use_cases,
            "parameters": self.parameters,
            "parameter_guide": self.parameter_guide,
            "output_guide": self.output_guide,
            "limitations": self.limitations,
        }
