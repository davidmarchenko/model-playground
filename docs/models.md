# Model Details

Detailed documentation for specialized models in Model Playground.

## Music Generation (ACE-Step 1.5)

Generate original music from text descriptions. Describe what you want, optionally add lyrics, and get an MP3.

### Quick Start

```bash
./generate-music "calm piano, relaxing ambient"
```

That's it! The MP3 saves to `Outputs/Music/Ace-Step-1.5/` and auto-plays on Mac.

### Examples

```bash
# Instrumental background music
./generate-music "lo-fi hip hop, chill beats, rainy day vibes"

# Longer track with specific tempo
./generate-music "energetic electronic dance music" --duration 60 --bpm 128

# Song with vocals
./generate-music "indie folk song, acoustic guitar, warm" \
  --lyrics "[verse]
Walking down the road today
Sunshine lighting up my way
[chorus]
This is where I belong
Singing my simple song"

# High quality (slower, but better)
./generate-music "epic orchestral, cinematic trailer" --quality 3

# Reproduce a result you liked
./generate-music "jazz piano trio" --seed 12345
```

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--duration N` | 30 | Track length in seconds (10-600) |
| `--bpm N` | auto | Beats per minute (30-300). Leave empty for AI to decide |
| `--lyrics "..."` | none | Add vocals. Use `[verse]`, `[chorus]`, `[bridge]` tags |
| `--instrumental` | false | Force instrumental even if lyrics provided |
| `--quality N` | 1 | **1** = fast (~30s), **2** = balanced, **3** = high quality (~3min) |
| `--seed N` | random | Use same seed to recreate identical output |
| `--format` | mp3 | Output format: `mp3`, `wav`, or `flac` |

Run `./generate-music --help` for the full reference.

### Writing Good Prompts

**Be specific about style:**
```
"smooth jazz, late night, saxophone solo, walking bass"
"aggressive metal, double bass drums, distorted guitars"
"ambient electronic, ethereal pads, slow build"
```

**Combine multiple elements:**
```
"lo-fi hip hop meets classical piano, rainy mood, vinyl crackle"
"80s synthwave with modern production, driving arpeggios"
```

**Describe the feeling:**
```
"triumphant orchestral, hero's journey, building to climax"
"melancholic indie, introspective, acoustic guitar and soft vocals"
```

### Lyrics Format

Structure your lyrics with tags:

```
[verse]
First verse goes here
Each line on its own

[chorus]
Catchy repeated part
The hook everyone remembers

[verse]
Second verse continues
The story moves forward

[bridge]
A different section
Changes the energy

[chorus]
Back to the hook
One more time
```

### API Reference

**Endpoint:** `POST /generate-music`

**Request:**
```json
{
  "prompt": "jazz with saxophone, smooth",
  "lyrics": "[verse] Walking down... [chorus] Oh yeah...",
  "duration_seconds": 30,
  "bpm": 120,
  "inference_steps": 8,
  "guidance_scale": 7.0,
  "seed": -1,
  "output_format": "mp3"
}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string | required | Music description (max 512 chars) |
| `lyrics` | string | "" | Optional lyrics with section tags |
| `instrumental` | bool | false | Ignore lyrics, instrumental only |
| `duration_seconds` | float | 30 | Track length (10-600) |
| `bpm` | int | null | Tempo (30-300), null = AI decides |
| `inference_steps` | int | 8 | Quality: 8=fast, 27=balanced, 50=best |
| `guidance_scale` | float | 7.0 | How closely to follow prompt (1-20) |
| `seed` | int | -1 | Random seed (-1 = random) |
| `output_format` | string | "mp3" | "mp3", "wav", or "flac" |

**Response:**
```json
{
  "audio_data": "base64-encoded-audio...",
  "duration_seconds": 30.0,
  "sample_rate": 48000,
  "format": "mp3",
  "seed_used": 8675309,
  "generation_time_ms": 4521.3
}
```

Decode `audio_data` from base64 to get the audio file.

## RI3D — Repair and Inpaint for 3D View Synthesis

Used by the ESW (Expandable Splat World) pipeline in the Martini repo. Cleans up and fills holes in splat-rendered views.

### Repair

Cleans rendering artifacts from splat-based rendering.

```bash
curl -X POST http://localhost:8080/ri3d/repair \
  -H "Content-Type: application/json" \
  -d '{
    "image": "<base64 uint8 image>",
    "image_shape": [512, 512, 3],
    "mode": "repair",
    "buffer_depth": "<base64 float32>",
    "buffer_depth_shape": [512, 512],
    "buffer_depth_dtype": "float32"
  }'
```

### Inpaint

Fills disoccluded regions using a hole mask.

```bash
curl -X POST http://localhost:8080/ri3d/inpaint \
  -H "Content-Type: application/json" \
  -d '{
    "image": "<base64 uint8 image>",
    "image_shape": [512, 512, 3],
    "mode": "inpaint",
    "buffer_hole_mask": "<base64 bool mask>",
    "buffer_hole_mask_shape": [512, 512],
    "buffer_hole_mask_dtype": "bool"
  }'
```

**Response** (both endpoints):
```json
{
  "image": "<base64 uint8 result>",
  "image_shape": [512, 512, 3]
}
```

Currently uses a smart stub (Gaussian blur + OpenCV inpainting). Replace with real RI3D model weights when available.

## MVControl — Multi-View Consistent Generation

ControlNet-style conditioned generation for multi-view consistency in the ESW pipeline.

```bash
curl -X POST http://localhost:8080/mvcontrol/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "outdoor scene",
    "guidance_scale": 7.5,
    "num_steps": 50,
    "num_views": 2,
    "views": [
      {
        "conditioning": "<base64 uint8>",
        "conditioning_shape": [512, 512, 3],
        "depth": "<base64 float32>",
        "depth_shape": [512, 512],
        "normal": "<base64 float32>",
        "normal_shape": [512, 512, 3],
        "camera_pose": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
      }
    ]
  }'
```

**Response:**
```json
{
  "images": [
    { "data": "<base64 uint8>", "shape": [512, 512, 3] }
  ]
}
```

Currently uses a smart stub (depth-aware edge enhancement + per-view color variation). Replace with real MVControl model weights when available.
