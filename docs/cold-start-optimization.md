# Cold Start Optimization

Notes on reducing model loading latency for future reference.

## Current Cold Start Breakdown

When a model loads for the first time:

| Phase | Time | Description |
|-------|------|-------------|
| Download weights | 60-120 sec | Fetching from HuggingFace |
| Load into GPU | 10-30 sec | Deserialize + transfer to VRAM |
| First inference | 1-5 sec | Initial forward pass |

**Total: ~90-150 seconds** for first request.

## Optimization Options

### 1. FlashPack (GPU Loading Optimization)

**What:** High-throughput file format for PyTorch that loads weights 2-6x faster.

**How it works:**
- Flattens entire state dict into continuous byte stream
- Memory-mapped reads with ~64MB CPU buffers
- Parallel CUDA streams for overlapping disk/CPU/GPU transfers
- Zero-copy tensor reconstruction

**Installation:**
```bash
pip install flashpack
```

**Usage:**
```python
import flashpack

# Convert checkpoint (one-time)
# CLI: flashpack convert model.safetensors -o model.flashpack

# Load in code
model = MyModel()
flashpack.assign_from_file(model, "model.flashpack")
```

**Limitations:**
- All weights must have identical dtypes (no quantized models)
- No device mapping for multi-GPU
- Can't transform state dict during load

**When to use:**
- Pre-baked weights in container or GCS
- Frequent container restarts
- Runtime model switching

**Impact:** Reduces GPU loading phase from ~10-30s to ~3-10s. Does NOT help with download phase.

**Source:** https://blog.fal.ai/introducing-flashpack-lightning-fast-model-loading-for-pytorch/

---

### 2. Pre-baked Weights in Container ✅ IMPLEMENTED

**What:** Download model weights at Docker build time instead of runtime.

**Status:** Now the default behavior in `base/build.sh`

**How it works:**
```dockerfile
# In base/Dockerfile
RUN python -c "from depth_anything_3.api import DepthAnything3; DepthAnything3.from_pretrained('depth-anything/DA3MONO-LARGE')"
```

**To rebuild with latest weights:**
```bash
cd base && ./build.sh
```

**Pros:**
- Eliminates download phase entirely (~60-120s savings)
- Predictable cold start times
- First inference is fast

**Cons:**
- Larger Docker images (~10-15 GB)
- Longer build times (~15-20 min)
- Need to rebuild to update model versions

**When to rebuild:**
- Adding new models to models.yaml
- Model weights are updated upstream (rare)
- Updating Python dependencies

---

### 3. GCS Model Cache

**What:** Store model weights in Google Cloud Storage, download from there instead of HuggingFace.

**How:**
```python
# Download from GCS (faster, no rate limits)
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("model-weights-bucket")
blob = bucket.blob("models/depth-anything-3/model.safetensors")
blob.download_to_filename("/tmp/model.safetensors")
```

**Pros:**
- Faster than HuggingFace (same region as Cloud Run)
- No rate limiting
- Can use FlashPack format

**Cons:**
- Need to manage model versions manually
- Storage costs (~$0.02/GB/month)

**When to use:** High-traffic services where HF rate limits are an issue.

---

### 4. Keep Warm Instances

**What:** Set `min-instances=1` to always have a warm container.

**How:**
```bash
gcloud run deploy service-name \
    --min-instances 1 \
    # ... other flags
```

**Pros:**
- No cold starts at all
- Instant responses

**Cons:**
- Continuous cost (~$0.70/hr for L4 GPU = ~$500/month)

**When to use:** Production services with consistent traffic.

---

### 5. Model Warmup Endpoint

**What:** Call `/warmup` after deploy to pre-load model before real traffic.

**Already implemented:** `POST /warmup` endpoint exists in server.py.

**Usage:**
```bash
# After deploy
curl -X POST https://service-url/warmup
```

**When to use:** Always, for any deployment where you want fast first real request.

---

## Recommendation by Use Case

| Use Case | Recommended Approach |
|----------|---------------------|
| Prototyping | Current setup + `/warmup` call |
| Demo/presentation | min-instances=1 |
| Production (low traffic) | Pre-baked weights + FlashPack |
| Production (high traffic) | GCS cache + FlashPack + min-instances=1 |

## Implementation Priority

If cold starts become a problem, implement in this order:

1. **Always call `/warmup` after deploy** (free, immediate benefit)
2. **Pre-bake weights in Dockerfile** (medium effort, big impact)
3. **Add FlashPack** (medium effort, moderate impact)
4. **GCS model cache** (higher effort, good for scale)
5. **min-instances=1** (easy but expensive)

## Future Work

- [ ] Add FlashPack to base image dependencies
- [ ] Create script to convert and upload models to GCS in FlashPack format
- [ ] Add `--prebake-weights` flag to deploy.sh
- [ ] Benchmark actual cold start times for each model
