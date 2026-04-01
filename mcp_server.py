#!/usr/bin/env python3
"""
MCP Server for Model Playground

Exposes the Model Playground API as MCP tools that can be used by Claude agents.

Usage:
    python mcp_server.py

Or add to Claude Code's MCP config:
    {
        "mcpServers": {
            "model-playground": {
                "command": "python",
                "args": ["/path/to/mcp_server.py"],
                "env": {
                    "MODEL_PLAYGROUND_URL": "https://model-playground-xxx.run.app"
                }
            }
        }
    }
"""

import os
import httpx
import asyncio
from typing import Any

# MCP SDK imports
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent
except ImportError:
    print("MCP SDK not installed. Install with: pip install mcp")
    print("This server exposes Model Playground as MCP tools for Claude agents.")
    exit(1)

# Configuration
SERVICE_URL = os.getenv("MODEL_PLAYGROUND_URL", "https://your-model-playground.run.app")
TIMEOUT = 120  # seconds - models can be slow on cold start

# Create the MCP server
server = Server("model-playground")


async def call_api(endpoint: str, method: str = "GET", data: dict = None) -> dict:
    """Make an API call to Model Playground."""
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        url = f"{SERVICE_URL}{endpoint}"
        if method == "GET":
            response = await client.get(url)
        else:
            response = await client.post(url, json=data)
        response.raise_for_status()
        return response.json()


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available MCP tools."""

    # Fetch current model's parameters dynamically
    try:
        params_response = await call_api("/params")
        model_params = params_response.get("parameters", [])
        model_name = params_response.get("model", "unknown")
    except Exception:
        model_params = []
        model_name = "depth-anything-3"

    # Build properties schema from model parameters
    param_properties = {}
    for p in model_params:
        prop = {
            "type": p["type"] if p["type"] != "bool" else "boolean",
            "description": p.get("description", ""),
        }
        if p.get("choices"):
            prop["enum"] = p["choices"]
        if p.get("default") is not None:
            prop["default"] = p["default"]
        param_properties[p["name"]] = prop

    return [
        Tool(
            name="run_depth_estimation",
            description=f"""Run depth estimation on an image using {model_name}.

Returns a depth map showing how far each pixel is from the camera.
Near objects appear white, far objects appear black (unless inverted).

Use cases:
- 3D scene reconstruction
- Object distance measurement
- Image editing (blur backgrounds, etc.)
- Robotics and autonomous vehicles

The model runs on GPU and may take 30-60 seconds on first call (cold start).
Subsequent calls are faster (~1 second).""",
            inputSchema={
                "type": "object",
                "properties": {
                    "image_url": {
                        "type": "string",
                        "description": "URL of the image to process. Must be a publicly accessible image URL (https://...).",
                    },
                    "return_url": {
                        "type": "boolean",
                        "description": "If true, returns a shareable URL instead of base64 data. Useful for sharing results.",
                        "default": False,
                    },
                    **param_properties,
                },
                "required": ["image_url"],
            },
        ),
        Tool(
            name="get_model_status",
            description="""Check the status of the Model Playground service.

Returns:
- Whether the service is running
- Which model is loaded
- GPU type and cost per hour
- Whether the model is ready for inference

Use this to check if the service is available before running inference.""",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="get_model_parameters",
            description="""Get available parameters for the current model.

Returns a list of parameters you can pass to run_depth_estimation,
including their types, defaults, and valid values.

Use this to discover what options are available for customizing inference.""",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="get_usage_stats",
            description="""Get usage statistics for the Model Playground service.

Returns:
- Total requests processed
- Success/failure counts
- Average inference time
- Estimated session cost
- Recent request history

Use this to monitor usage and costs.""",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="warmup_model",
            description="""Pre-load the model to avoid cold start delays.

Call this before running inference if you want faster response times.
The model takes 30-60 seconds to load on first call.

Returns immediately if model is already loaded.""",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="get_model_guide",
            description="""Get comprehensive documentation for the current model.

Returns detailed information to help you understand:
- What the model does and how it works
- Use cases with example prompts (when to use this model)
- Parameter guide with technical details AND practical effects
- How to interpret the output
- Known limitations

**IMPORTANT**: Call this FIRST before using the model to understand:
1. If this model is appropriate for the user's task
2. Which parameters to use for their specific need
3. How to interpret and explain the results

This is essential context for making good decisions about depth estimation.""",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Execute an MCP tool."""

    try:
        if name == "run_depth_estimation":
            # Extract standard params
            image_url = arguments.get("image_url")
            if not image_url:
                return [TextContent(type="text", text="Error: image_url is required")]

            return_url = arguments.get("return_url", False)

            # Extract model-specific params
            params = {}
            for key, value in arguments.items():
                if key not in ["image_url", "return_url"]:
                    params[key] = value

            # Call the API
            result = await call_api("/predict", "POST", {
                "image_url": image_url,
                "return_url": return_url,
                "params": params,
            })

            # Format response
            model = result.get("model", "unknown")
            res = result.get("result", {})

            output = f"**Depth Estimation Complete**\n\n"
            output += f"- Model: {model}\n"
            output += f"- Size: {res.get('width', '?')}x{res.get('height', '?')}\n"
            output += f"- Depth range: {res.get('depth_min', '?'):.3f} to {res.get('depth_max', '?'):.3f}\n"

            if res.get("params_used"):
                output += f"- Parameters: {res['params_used']}\n"

            if res.get("depth_map_url"):
                output += f"\n**Result URL:** {res['depth_map_url']}\n"
            elif res.get("depth_map"):
                output += f"\n**Result:** Base64 PNG data ({len(res['depth_map'])} chars)\n"
                output += "Use return_url=true to get a shareable URL instead.\n"

            if res.get("request_id"):
                output += f"\nRequest ID: {res['request_id']}"

            return [TextContent(type="text", text=output)]

        elif name == "get_model_status":
            result = await call_api("/health")
            output = f"**Model Playground Status**\n\n"
            output += f"- Status: {result.get('status', 'unknown')}\n"
            output += f"- Model: {result.get('model_name', 'unknown')}\n"
            output += f"- Model status: {result.get('model_status', 'unknown')}\n"
            output += f"- GPU: {result.get('gpu_type', 'unknown')}\n"
            output += f"- Cost: {result.get('cost_per_hour', 'unknown')}/hour\n"
            return [TextContent(type="text", text=output)]

        elif name == "get_model_parameters":
            result = await call_api("/params")
            output = f"**Parameters for {result.get('model', 'unknown')}**\n\n"
            for p in result.get("parameters", []):
                output += f"### {p['name']}\n"
                output += f"- Type: {p['type']}\n"
                output += f"- Default: {p.get('default', 'None')}\n"
                if p.get("choices"):
                    output += f"- Options: {', '.join(p['choices'])}\n"
                output += f"- Description: {p.get('description', 'No description')}\n\n"
            return [TextContent(type="text", text=output)]

        elif name == "get_usage_stats":
            result = await call_api("/stats")
            cost = result.get("cost_estimate", {})
            output = f"**Usage Statistics**\n\n"
            output += f"- Total requests: {result.get('total_requests', 0)}\n"
            output += f"- Successful: {result.get('successful_requests', 0)}\n"
            output += f"- Failed: {result.get('failed_requests', 0)}\n"
            output += f"- Avg inference time: {result.get('avg_inference_time_ms', 0):.0f}ms\n"
            output += f"- Running since: {result.get('started_at', 'unknown')[:19]}\n"
            output += f"\n**Cost**\n"
            output += f"- GPU: {result.get('gpu_type', 'unknown')}\n"
            output += f"- Rate: {cost.get('hourly_rate', '?')}/hour\n"
            output += f"- Session: {cost.get('session_hours', 0):.2f} hours\n"
            output += f"- Estimated cost: {cost.get('session_cost', '?')}\n"
            return [TextContent(type="text", text=output)]

        elif name == "warmup_model":
            result = await call_api("/warmup", "POST")
            return [TextContent(
                type="text",
                text=f"Model {result.get('model', 'unknown')} is {result.get('status', 'unknown')}."
            )]

        elif name == "get_model_guide":
            result = await call_api("/model/guide")
            output = f"# {result.get('name', 'Model')} Guide\n\n"

            # Description
            output += f"## What it does\n{result.get('detailed_description', result.get('description', 'No description'))}\n\n"

            # Use cases
            use_cases = result.get("use_cases", [])
            if use_cases:
                output += "## Use Cases\n\n"
                for uc in use_cases:
                    output += f"### {uc.get('title', 'Use Case')}\n"
                    output += f"{uc.get('description', '')}\n"
                    if uc.get('example_prompt'):
                        output += f"*Example: \"{uc['example_prompt']}\"*\n"
                    output += "\n"

            # Parameter guide
            param_guide = result.get("parameter_guide", [])
            if param_guide:
                output += "## Parameter Guide\n\n"
                for pg in param_guide:
                    output += f"### {pg.get('name', 'param')}\n"
                    output += f"**Technical:** {pg.get('technical', 'N/A')}\n\n"
                    output += f"**Practical:**\n{pg.get('practical', 'N/A')}\n\n"
                    recs = pg.get("recommendations", [])
                    if recs:
                        output += "**Recommendations:**\n"
                        for r in recs:
                            output += f"- {r}\n"
                    output += "\n"

            # Output guide
            output_guide = result.get("output_guide", {})
            if output_guide:
                output += "## Interpreting Output\n\n"
                output += f"{output_guide.get('interpretation', '')}\n\n"
                fields = output_guide.get("fields", {})
                if fields:
                    output += "**Response fields:**\n"
                    for fname, fdesc in fields.items():
                        output += f"- `{fname}`: {fdesc}\n"
                    output += "\n"

            # Limitations
            limitations = result.get("limitations", [])
            if limitations:
                output += "## Limitations\n\n"
                for lim in limitations:
                    output += f"- {lim}\n"

            return [TextContent(type="text", text=output)]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except httpx.TimeoutException:
        return [TextContent(
            type="text",
            text=f"Error: Request timed out after {TIMEOUT}s. The model may be loading (cold start). Try again in 30-60 seconds."
        )]
    except httpx.HTTPStatusError as e:
        error_detail = "Unknown error"
        try:
            error_detail = e.response.json().get("detail", str(e))
        except Exception:
            error_detail = str(e)
        return [TextContent(type="text", text=f"Error: {error_detail}")]
    except Exception as e:
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def main():
    """Run the MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
