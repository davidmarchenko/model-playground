#!/usr/bin/env python3
"""
Example: Using Model Playground with the Claude Agent SDK

This script demonstrates how to create custom tools that call the Model Playground
API and use them with the Claude Agent SDK.

Requirements:
    pip install claude-agent-sdk aiohttp

Usage:
    export ANTHROPIC_API_KEY=your-api-key
    export MODEL_PLAYGROUND_URL=https://your-service.run.app
    python agent_sdk_example.py
"""

import asyncio
import os
import aiohttp
from typing import Any

from claude_agent_sdk import query, ClaudeAgentOptions, tool, create_sdk_mcp_server

# Configuration
SERVICE_URL = os.getenv("MODEL_PLAYGROUND_URL", "https://model-playground-xxx.run.app")


# =============================================================================
# Custom Tools
# =============================================================================

@tool(
    "run_depth_estimation",
    "Run depth estimation on an image to analyze distances. Returns a depth map "
    "showing how far each pixel is from the camera. Near objects appear white, "
    "far objects appear black (unless inverted).",
    {
        "image_url": str,
        "colormap": str,  # Optional: gray, plasma, viridis, magma, inferno
        "invert": bool,   # Optional: invert depth values
        "return_url": bool,  # Optional: return shareable URL instead of base64
    }
)
async def run_depth_estimation(args: dict[str, Any]) -> dict[str, Any]:
    """Process an image through the depth estimation model."""
    async with aiohttp.ClientSession() as session:
        # Build params dict excluding standard fields
        params = {
            k: v for k, v in args.items()
            if k not in ["image_url", "return_url"] and v is not None
        }

        async with session.post(
            f"{SERVICE_URL}/predict",
            json={
                "image_url": args["image_url"],
                "return_url": args.get("return_url", True),
                "params": params
            },
            timeout=aiohttp.ClientTimeout(total=120)
        ) as response:
            result = await response.json()

            # Handle structured errors
            if result.get("error"):
                return {
                    "content": [{
                        "type": "text",
                        "text": (
                            f"Error ({result['code']}): {result['message']}\n"
                            f"Suggestion: {result.get('suggestion', 'N/A')}"
                        )
                    }]
                }

            # Format successful response
            res = result.get("result", {})
            output = "Depth estimation complete!\n"
            output += f"- Model: {result.get('model', 'unknown')}\n"
            output += f"- Size: {res.get('width')}x{res.get('height')}\n"
            output += f"- Depth range: {res.get('depth_min', 0):.3f} to {res.get('depth_max', 1):.3f}\n"
            if res.get("params_used"):
                output += f"- Parameters: {res['params_used']}\n"
            if res.get("depth_map_url"):
                output += f"- Result URL: {res['depth_map_url']}\n"

            return {"content": [{"type": "text", "text": output}]}


@tool(
    "check_model_status",
    "Check if the Model Playground service is running and ready for inference. "
    "Use this before running inference to avoid cold start surprises.",
    {}
)
async def check_model_status(args: dict[str, Any]) -> dict[str, Any]:
    """Check service health and model readiness."""
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(
                f"{SERVICE_URL}/health",
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                result = await response.json()

                status_emoji = "Ready" if result.get("model_status") == "loaded" else "Loading..."

                return {
                    "content": [{
                        "type": "text",
                        "text": (
                            f"Model Playground Status: {status_emoji}\n"
                            f"- Service: {result.get('status')}\n"
                            f"- Model: {result.get('model_name')}\n"
                            f"- Model status: {result.get('model_status')}\n"
                            f"- GPU: {result.get('gpu_type')}\n"
                            f"- Cost: {result.get('cost_per_hour')}/hour"
                        )
                    }]
                }
        except Exception as e:
            return {
                "content": [{
                    "type": "text",
                    "text": f"Error connecting to service: {str(e)}\nIs the service running?"
                }]
            }


@tool(
    "get_model_parameters",
    "Get available parameters for the current depth estimation model. "
    "Use this to discover what options are available before running inference.",
    {}
)
async def get_model_parameters(args: dict[str, Any]) -> dict[str, Any]:
    """Discover available model parameters."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{SERVICE_URL}/params") as response:
            result = await response.json()

            output = f"Parameters for {result.get('model')}:\n\n"
            for p in result.get("parameters", []):
                output += f"**{p['name']}** ({p['type']})\n"
                output += f"  {p.get('description', 'No description')}\n"
                if p.get("choices"):
                    output += f"  Options: {', '.join(p['choices'])}\n"
                output += f"  Default: {p.get('default')}\n\n"

            return {"content": [{"type": "text", "text": output}]}


@tool(
    "warmup_model",
    "Pre-load the model to avoid cold start delays. Call this before running "
    "inference if you want faster response times. Takes 30-60 seconds on first call.",
    {}
)
async def warmup_model(args: dict[str, Any]) -> dict[str, Any]:
    """Trigger model loading without running inference."""
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{SERVICE_URL}/warmup",
            timeout=aiohttp.ClientTimeout(total=120)
        ) as response:
            result = await response.json()

            return {
                "content": [{
                    "type": "text",
                    "text": f"Model {result.get('model', 'unknown')} is {result.get('status', 'unknown')}."
                }]
            }


@tool(
    "get_model_guide",
    "Get comprehensive documentation for the depth estimation model. "
    "Returns: what the model does, use cases, detailed parameter guide with "
    "technical AND practical effects, how to interpret outputs, and limitations. "
    "IMPORTANT: Call this FIRST to understand when to use the model and how to "
    "choose parameters for the user's specific task.",
    {}
)
async def get_model_guide(args: dict[str, Any]) -> dict[str, Any]:
    """Get the full model guide for informed decision-making."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{SERVICE_URL}/model/guide") as response:
            result = await response.json()

            # Format the guide as readable text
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

            # Parameter guide (key for agents!)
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

            # Output interpretation
            output_guide = result.get("output_guide", {})
            if output_guide:
                output += "## Interpreting Output\n\n"
                output += f"{output_guide.get('interpretation', '')}\n\n"

            # Limitations
            limitations = result.get("limitations", [])
            if limitations:
                output += "## Limitations\n\n"
                for lim in limitations:
                    output += f"- {lim}\n"

            return {"content": [{"type": "text", "text": output}]}


# =============================================================================
# Create the MCP Server
# =============================================================================

model_playground_server = create_sdk_mcp_server(
    name="model-playground",
    version="1.0.0",
    tools=[
        run_depth_estimation,
        check_model_status,
        get_model_parameters,
        warmup_model,
        get_model_guide,
    ]
)


# =============================================================================
# Main
# =============================================================================

async def main():
    """Run an example agent that uses Model Playground."""

    print("Starting Model Playground Agent...")
    print(f"Service URL: {SERVICE_URL}")
    print("-" * 50)

    # Example prompt - the agent will check status, discover params, and run inference
    prompt = """
    Please help me analyze an image:
    1. First check if the model service is ready
    2. Show me what parameters are available
    3. Run depth estimation on this image: https://picsum.photos/800/600
       Use the 'plasma' colormap for a more colorful visualization
    """

    async for message in query(
        prompt=prompt,
        options=ClaudeAgentOptions(
            mcp_servers={"model-playground": model_playground_server},
            allowed_tools=[
                "mcp__model-playground__run_depth_estimation",
                "mcp__model-playground__check_model_status",
                "mcp__model-playground__get_model_parameters",
                "mcp__model-playground__warmup_model",
                "mcp__model-playground__get_model_guide",
            ],
            max_turns=10,
        )
    ):
        # Print results as they stream
        if hasattr(message, "result"):
            print("\n" + "=" * 50)
            print("RESULT:")
            print(message.result)
        elif hasattr(message, "content"):
            # Tool outputs
            print(f"\n[{message.type}] {getattr(message, 'content', '')[:200]}")


if __name__ == "__main__":
    # Check for API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY environment variable not set")
        print("Get your key from: https://platform.claude.com/")
        exit(1)

    asyncio.run(main())
