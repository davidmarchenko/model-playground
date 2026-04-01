#!/usr/bin/env python3
"""
Run inference and save results locally or get a shareable URL.

Usage:
    python run_inference.py <image_url> [options]

Examples:
    # Save locally (auto-organized by model and date)
    python run_inference.py https://picsum.photos/400/300

    # Save to specific file
    python run_inference.py https://example.com/photo.jpg --output my_result.png

    # Get a shareable URL (uploads to GCS)
    python run_inference.py https://example.com/photo.jpg --url
"""

import argparse
import json
import base64
import urllib.request
from datetime import datetime
from pathlib import Path

# Configuration
DEFAULT_SERVICE_URL = "https://your-model-playground.run.app"

def parse_params(params_str: str) -> dict:
    """Parse comma-separated key=value params into a dict."""
    if not params_str:
        return {}
    result = {}
    for pair in params_str.split(","):
        if "=" in pair:
            key, value = pair.split("=", 1)
            key = key.strip()
            value = value.strip()
            # Convert types
            if value.lower() == "true":
                result[key] = True
            elif value.lower() == "false":
                result[key] = False
            elif value.isdigit():
                result[key] = int(value)
            else:
                result[key] = value
    return result


def predict(image_url: str, return_url: bool = False, params: dict = None, service_url: str = DEFAULT_SERVICE_URL) -> dict:
    """Call the model API."""
    print(f"Processing: {image_url}")

    payload = {"image_url": image_url}
    if return_url:
        payload["return_url"] = True
    if params:
        payload["params"] = params
        print(f"Parameters: {params}")

    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        f"{service_url}/predict",
        data=data,
        headers={"Content-Type": "application/json"}
    )

    print("Waiting for model (first call may take ~60s)...")
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.loads(response.read())


def save_result(result: dict, output_path: Path) -> Path:
    """Save the depth map to a file."""
    if "depth_map" not in result["result"]:
        raise ValueError("No depth_map in result (did you use --url?)")

    depth_map_b64 = result["result"]["depth_map"]
    depth_map_bytes = base64.b64decode(depth_map_b64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(depth_map_bytes)

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Run model inference")
    parser.add_argument("image_url", help="URL of image to process")
    parser.add_argument("--output", "-o", help="Output file path (for local save)")
    parser.add_argument("--url", "-u", action="store_true", help="Return shareable URL instead of saving locally")
    parser.add_argument("--model", "-m", default="depth-anything-3", help="Model name (for organizing local outputs)")
    parser.add_argument("--service-url", default=DEFAULT_SERVICE_URL, help="Service URL")
    parser.add_argument("--no-open", action="store_true", help="Don't open the result")
    parser.add_argument("--params", "-p", help="Model params as 'key=value,key2=value2'")
    args = parser.parse_args()

    # Parse params
    params = parse_params(args.params) if args.params else None

    # Run inference
    result = predict(args.image_url, return_url=args.url, params=params, service_url=args.service_url)

    print(f"Model: {result['model']}")
    print(f"Size: {result['result']['width']}x{result['result']['height']}")
    if "params_used" in result["result"]:
        print(f"Params: {result['result']['params_used']}")

    if args.url:
        # URL mode - just print the URL
        if "depth_map_url" in result["result"]:
            url = result["result"]["depth_map_url"]
            print(f"\nShareable URL:\n  {url}")
        else:
            print("\nGCS upload failed, falling back to base64")
            print("(You may need to set up the GCS bucket first)")
    else:
        # Local save mode
        if args.output:
            output_path = Path(args.output)
        else:
            # Auto-generate path: outputs/<model>/<date>/<timestamp>.png
            script_dir = Path(__file__).parent
            date_str = datetime.now().strftime("%Y-%m-%d")
            time_str = datetime.now().strftime("%H%M%S")
            output_path = script_dir.parent / "outputs" / args.model / date_str / f"{time_str}.png"

        saved_path = save_result(result, output_path)
        print(f"\nSaved: {saved_path}")

        # Open file
        if not args.no_open:
            import subprocess
            try:
                subprocess.run(["open", str(saved_path)], check=True)
            except:
                print(f"Open manually: {saved_path}")


if __name__ == "__main__":
    main()
