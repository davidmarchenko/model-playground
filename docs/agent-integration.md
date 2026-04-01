# Agent Integration Guide

How to use Model Playground with AI agents (Claude Agent SDK, LangChain, etc.).

## Overview

Model Playground is designed to be agent-friendly:

- **Claude Agent SDK**: Custom tools via `@tool` decorator
- **Claude Code CLI**: MCP server for direct integration
- **Structured Errors**: Machine-readable error codes with suggestions
- **Parameter Discovery**: Agents can discover available options at runtime
- **OpenAPI Spec**: Full API documentation at `/docs`

## Option 1: Claude Agent SDK (Recommended)

The Claude Agent SDK lets you define custom tools that call the Model Playground API. Tools are defined inline using the `@tool` decorator and `create_sdk_mcp_server`.

### Setup

```bash
pip install claude-agent-sdk aiohttp
```

### Define Custom Tools

```python
import asyncio
import aiohttp
from claude_agent_sdk import query, ClaudeAgentOptions, tool, create_sdk_mcp_server
from typing import Any

SERVICE_URL = "https://model-playground-xxx.run.app"

@tool(
    "run_depth_estimation",
    "Run depth estimation on an image to analyze distances. Returns a depth map showing how far each pixel is from the camera.",
    {
        "image_url": str,
        "colormap": str,  # Optional: gray, plasma, viridis, magma, inferno
        "return_url": bool,  # Optional: return shareable URL instead of base64
    }
)
async def run_depth_estimation(args: dict[str, Any]) -> dict[str, Any]:
    """Process an image through the depth estimation model."""
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{SERVICE_URL}/predict",
            json={
                "image_url": args["image_url"],
                "return_url": args.get("return_url", True),
                "params": {
                    k: v for k, v in args.items()
                    if k not in ["image_url", "return_url"]
                }
            },
            timeout=aiohttp.ClientTimeout(total=120)
        ) as response:
            result = await response.json()

            if result.get("error"):
                return {
                    "content": [{
                        "type": "text",
                        "text": f"Error ({result['code']}): {result['message']}\nSuggestion: {result.get('suggestion', 'N/A')}"
                    }]
                }

            res = result.get("result", {})
            output = f"Depth estimation complete!\n"
            output += f"- Size: {res.get('width')}x{res.get('height')}\n"
            output += f"- Depth range: {res.get('depth_min', 0):.3f} to {res.get('depth_max', 1):.3f}\n"
            if res.get("depth_map_url"):
                output += f"- Result URL: {res['depth_map_url']}\n"

            return {"content": [{"type": "text", "text": output}]}


@tool(
    "check_model_status",
    "Check if the Model Playground service is running and ready for inference.",
    {}
)
async def check_model_status(args: dict[str, Any]) -> dict[str, Any]:
    """Check service health and model readiness."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{SERVICE_URL}/health") as response:
            result = await response.json()

            return {
                "content": [{
                    "type": "text",
                    "text": f"Status: {result.get('status')}\n"
                           f"Model: {result.get('model_name')}\n"
                           f"Model status: {result.get('model_status')}\n"
                           f"GPU: {result.get('gpu_type')}\n"
                           f"Cost: {result.get('cost_per_hour')}/hour"
                }]
            }


@tool(
    "get_model_parameters",
    "Get available parameters for the depth estimation model.",
    {}
)
async def get_model_parameters(args: dict[str, Any]) -> dict[str, Any]:
    """Discover available model parameters."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{SERVICE_URL}/params") as response:
            result = await response.json()

            output = f"Parameters for {result.get('model')}:\n\n"
            for p in result.get("parameters", []):
                output += f"- {p['name']} ({p['type']}): {p.get('description', 'No description')}\n"
                if p.get("choices"):
                    output += f"  Options: {', '.join(p['choices'])}\n"
                output += f"  Default: {p.get('default')}\n\n"

            return {"content": [{"type": "text", "text": output}]}


# Create the MCP server with all tools
model_playground_server = create_sdk_mcp_server(
    name="model-playground",
    version="1.0.0",
    tools=[run_depth_estimation, check_model_status, get_model_parameters]
)
```

### Run an Agent

```python
async def main():
    async for message in query(
        prompt="Check if the model is ready, then analyze the depth in https://picsum.photos/400/300",
        options=ClaudeAgentOptions(
            mcp_servers={"model-playground": model_playground_server},
            allowed_tools=[
                "mcp__model-playground__run_depth_estimation",
                "mcp__model-playground__check_model_status",
                "mcp__model-playground__get_model_parameters",
            ]
        )
    ):
        if hasattr(message, "result"):
            print(message.result)

asyncio.run(main())
```

## Option 2: Claude Code CLI (MCP Server)

For interactive use with Claude Code, you can run the standalone MCP server.

### Setup

1. Install MCP SDK:
   ```bash
   pip install -r requirements-mcp.txt
   ```

2. Add to Claude Code's MCP config (`~/.claude/settings.json`):
   ```json
   {
     "mcpServers": {
       "model-playground": {
         "command": "python",
         "args": ["/path/to/Model_Playground/mcp_server.py"],
         "env": {
           "MODEL_PLAYGROUND_URL": "https://model-playground-xxx.run.app"
         }
       }
     }
   }
   ```

3. Claude Code can now use these tools:
   - `run_depth_estimation` - Process an image
   - `get_model_status` - Check service health
   - `get_model_parameters` - Discover available options
   - `get_usage_stats` - Monitor usage and costs
   - `warmup_model` - Pre-load for faster inference

## Option 3: Direct API Calls

For other agent frameworks, use the REST API directly.

### Workflow for Agents

1. **Understand the model** (recommended first step):
   ```
   GET /model/guide
   → Returns comprehensive documentation: use cases, parameter guide, output interpretation, limitations
   ```

2. **Check readiness**:
   ```
   GET /health
   → If model_status != "loaded", call POST /warmup
   ```

3. **Discover parameters** (quick reference):
   ```
   GET /params
   → Returns available options for the current model
   ```

4. **Run inference**:
   ```
   POST /predict
   {
     "image_url": "https://...",
     "params": {"colormap": "plasma"}
   }
   ```

5. **Generate 3D Gaussian Splat** (chain with depth):
   ```
   POST /splat
   {
     "tiles": [{"data": "<base64 RGB>", "depth": "<base64 depth>", "row": 0, "col": 0}],
     "camera_angle": 35
   }
   → Returns base64 PLY file with point_count and generation_time_ms
   ```

### Model Guide Endpoint

The `/model/guide` endpoint returns rich documentation to help agents make informed decisions:

```json
{
  "name": "Depth-Anything-3",
  "description": "Monocular depth estimation...",
  "detailed_description": "Full explanation of how it works...",
  "use_cases": [
    {
      "title": "Background Blur / Portrait Mode",
      "description": "When to use this...",
      "example_prompt": "I want to blur the background..."
    }
  ],
  "parameter_guide": [
    {
      "name": "colormap",
      "technical": "Applies a matplotlib colormap...",
      "practical": "Use 'gray' for processing, 'plasma' for display...",
      "recommendations": ["Use gray for masks", "Use viridis for accessibility"]
    }
  ],
  "output_guide": {
    "interpretation": "How to read the depth values...",
    "fields": {"depth_map": "Base64 PNG...", "depth_min": "..."}
  },
  "limitations": ["Relative depth only", "Struggles with mirrors..."]
}
```

### Error Handling

All errors return structured JSON:

```json
{
  "error": true,
  "code": "INVALID_IMAGE_URL",
  "message": "Image URL returned 404",
  "details": {"status_code": 404, "url": "https://..."},
  "suggestion": "Check that the URL is publicly accessible"
}
```

**Error Codes:**
| Code | Meaning | Suggestion |
|------|---------|------------|
| `MODEL_NOT_LOADED` | Model failed to load | Check logs, redeploy |
| `MODEL_LOADING` | Model is still loading | Wait 30-60s, retry |
| `INVALID_IMAGE_URL` | Can't download image | Check URL is public |
| `INVALID_IMAGE_FORMAT` | Not a valid image | Use JPG/PNG/WebP |
| `INVALID_PARAMETERS` | Unknown parameter | Check GET /params |
| `INFERENCE_FAILED` | Model error | Check image, retry |
| `TIMEOUT` | Request too slow (120s for /splat) | Retry with fewer/smaller tiles |
| `INTERNAL_ERROR` | Unexpected server error | Check logs, retry |

## OpenAPI Specification

Full API documentation with try-it-out interface:
- Swagger UI: `https://<your-service-url>/docs`
- ReDoc: `https://<your-service-url>/redoc`
- OpenAPI JSON: `https://<your-service-url>/openapi.json`

## Best Practices for Agents

1. **Always check `/health` first** — Avoid cold start surprises. Check both `model_status` and `splat_model_status`
2. **Use `/params` for discovery** — Don't hardcode parameters
3. **Handle timeouts gracefully** — First request can take 60s (model loading). `/splat` has a 120s timeout
4. **Use `return_url=true`** — Easier to share/display results
5. **Parse structured errors** — Use `code` field for programmatic handling
6. **Chain `/predict` → `/splat`** — Get depth first, then generate 3D. The depth map from `/predict` can be passed directly as the `depth` field in `/splat` tiles

## Example: LangChain Integration

```python
from langchain.tools import Tool
import httpx

def run_depth_estimation(image_url: str) -> str:
    """Run depth estimation on an image."""
    response = httpx.post(
        "https://model-playground-xxx.run.app/predict",
        json={"image_url": image_url, "return_url": True},
        timeout=120
    )
    result = response.json()
    if result.get("error"):
        return f"Error ({result['code']}): {result['message']}"
    return f"Depth map URL: {result['result'].get('depth_map_url', 'N/A')}"

depth_tool = Tool(
    name="depth_estimation",
    description="Analyze depth/distance in an image. Input: image URL. Output: depth map URL.",
    func=run_depth_estimation
)
```

## Example: OpenAI Function Calling

```python
tools = [{
    "type": "function",
    "function": {
        "name": "run_depth_estimation",
        "description": "Run depth estimation on an image to analyze distances",
        "parameters": {
            "type": "object",
            "properties": {
                "image_url": {
                    "type": "string",
                    "description": "Public URL of the image to analyze"
                },
                "colormap": {
                    "type": "string",
                    "enum": ["gray", "plasma", "viridis", "magma", "inferno"],
                    "description": "Color scheme for the depth visualization"
                }
            },
            "required": ["image_url"]
        }
    }
}]
```
