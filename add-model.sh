#!/bin/bash
set -e

# Add a new model to the playground
# Usage: ./add-model.sh <model-name> <pip-package> [description]

MODEL_NAME="${1:-}"
PIP_PACKAGE="${2:-}"
DESCRIPTION="${3:-TODO: Add description}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

if [ -z "$MODEL_NAME" ] || [ -z "$PIP_PACKAGE" ]; then
    echo "Usage: ./add-model.sh <model-name> <pip-package> [description]"
    echo ""
    echo "Examples:"
    echo "  ./add-model.sh segment-anything-2 'git+https://github.com/facebookresearch/segment-anything-2.git' 'Image segmentation from Meta'"
    echo "  ./add-model.sh whisper 'openai-whisper' 'Speech to text from OpenAI'"
    echo ""
    exit 1
fi

# Convert model-name to python module name and class name
MODULE_NAME="${MODEL_NAME//-/_}"
CLASS_NAME=$(echo "$MODEL_NAME" | sed 's/-/ /g' | awk '{for(i=1;i<=NF;i++) $i=toupper(substr($i,1,1)) tolower(substr($i,2))}1' | sed 's/ //g')Model

echo -e "${YELLOW}Adding model: ${MODEL_NAME}${NC}"
echo ""

# 1. Add to models.yaml
echo -e "${YELLOW}1. Adding to models.yaml...${NC}"
if grep -q "^  ${MODEL_NAME}:" models.yaml; then
    echo "   Model already exists in models.yaml"
else
    # Add before the comment section or at the end of models section
    cat >> models.yaml << EOF

  ${MODEL_NAME}:
    pip: "${PIP_PACKAGE}"
    description: "${DESCRIPTION}"
    gpu_memory: "8GB"
EOF
    echo "   Added ${MODEL_NAME} to models.yaml"
fi

# 2. Create model wrapper
MODEL_FILE="models/${MODULE_NAME}.py"
echo -e "${YELLOW}2. Creating model wrapper...${NC}"
if [ -f "$MODEL_FILE" ]; then
    echo "   ${MODEL_FILE} already exists, skipping"
else
    cat > "$MODEL_FILE" << 'EOF'
import torch
from PIL import Image
from typing import Any
import base64
from io import BytesIO
import os

from models.base import BaseModel
from models import register_model


@register_model("MODEL_NAME_PLACEHOLDER")
class CLASS_NAME_PLACEHOLDER(BaseModel):
    """DESCRIPTION_PLACEHOLDER"""

    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def name(self) -> str:
        return "MODEL_NAME_PLACEHOLDER"

    def load(self) -> None:
        """Load the model - IMPLEMENT THIS"""
        from huggingface_hub import login

        # Login to HuggingFace if token provided
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            login(token=hf_token)

        # TODO: Implement model loading
        # Example:
        # from some_package import Model
        # self.model = Model.from_pretrained("model-name")
        # self.model = self.model.to(self.device)
        raise NotImplementedError("TODO: Implement load() method")

    def predict(self, image: Image.Image, **kwargs) -> Any:
        """Run inference - IMPLEMENT THIS"""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # TODO: Implement inference
        # Example:
        # result = self.model(image)
        #
        # Return a dict with your results:
        # return {
        #     "output": result,
        #     "width": image.width,
        #     "height": image.height,
        # }
        raise NotImplementedError("TODO: Implement predict() method")
EOF

    # Replace placeholders
    sed -i '' "s/MODEL_NAME_PLACEHOLDER/${MODEL_NAME}/g" "$MODEL_FILE"
    sed -i '' "s/CLASS_NAME_PLACEHOLDER/${CLASS_NAME}/g" "$MODEL_FILE"
    sed -i '' "s/DESCRIPTION_PLACEHOLDER/${DESCRIPTION}/g" "$MODEL_FILE"

    echo "   Created ${MODEL_FILE}"
fi

# 3. Add import to models/__init__.py
echo -e "${YELLOW}3. Updating models/__init__.py...${NC}"
IMPORT_LINE="from models import ${MODULE_NAME}"
if grep -q "$IMPORT_LINE" models/__init__.py; then
    echo "   Import already exists"
else
    echo "$IMPORT_LINE" >> models/__init__.py
    echo "   Added import for ${MODULE_NAME}"
fi

echo ""
echo -e "${GREEN}Model ${MODEL_NAME} added!${NC}"
echo ""
echo "Next steps:"
echo ""
echo "  1. Edit the model wrapper to implement load() and predict():"
echo "     ${MODEL_FILE}"
echo ""
echo "  2. Rebuild the base image (includes new pip package):"
echo "     cd base && ./build.sh"
echo ""
echo "  3. Deploy:"
echo "     ./deploy.sh ${MODEL_NAME}-service ${MODEL_NAME}"
echo ""
