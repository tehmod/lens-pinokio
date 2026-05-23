# Lens for Pinokio

This is an unofficial Pinokio launcher for [Microsoft Lens](https://github.com/microsoft/Lens), a 3.8B parameter text-to-image diffusion model. It installs the upstream repo into `app/` and adds a small local web demo around the upstream `inference.py` CLI.

This launcher is for Pinokio. It is not an official Microsoft project, and it does not vendor the Lens model or source repo.

## Tested Setup

So far this launcher has only been tested on:

- Linux
- NVIDIA GeForce RTX 5090 with 32 GB VRAM
- CUDA 12.8 PyTorch wheels
- Pinokio's `ai` bundle with Python 3.12

Windows support is best-effort and currently untested. The installer uses the same CUDA 12.8 PyTorch wheels on Linux and Windows, prints a CUDA self-test after dependency installation, and treats `hf_transfer` as an optional accelerator so Windows installs can continue with standard Hugging Face downloads if that package is unavailable.

The default demo profile is meant to be kind to a GeForce RTX 5090: `microsoft/Lens-Turbo`, `1024`, `1:1`, `4` steps, CFG `1.0`, `bfloat16`, and CPU offload enabled. The full Lens checkpoint and 1440px buckets are still available from the web UI and API.

This launcher installs the CUDA 12.8 PyTorch wheels so the 5090's `sm_120` capability is supported. Upstream documents CUDA 12.6 as a tested environment for A100/V100-era GPUs, but that build warns on the 5090.

## Use

1. Add or download this repository in Pinokio.
2. Click **Install**.
2. Click **Start**.
3. Open **Web UI**.
4. Generate with the default Turbo profile first. The first run downloads model files from Hugging Face and can take a while.

If Hugging Face asks for gated-model access, accept the terms for the model repos in your browser and paste a token into the web form for that generation.

## VRAM Notes

Lens exposes the same memory controls documented upstream:

- `offload`: enables diffusers CPU offload for `text_encoder->transformer->vae`. On the Linux RTX 5090 test system this mode can still peak around 30 GB VRAM.
- `disable_mxfp4`: dequantizes the GPT-OSS text encoder to the selected dtype. This can push VRAM well beyond the 5090's 32 GB. On a 5090, leave this off first so MXFP4 can stay compact.
- `base_resolution`: use `1024` before trying `1440`.
- `repo_id`: use `microsoft/Lens-Turbo` for a quick 4-step demo, then try `microsoft/Lens` for the 20-step model.

RTX 4090 note: the RTX 4090 has 24 GB VRAM and is Ada Lovelace, not Blackwell. Some MXFP4 software paths may run on Ada-class GPUs, but native FP4 Tensor Core support is a Blackwell feature and Lens can still run out of VRAM on 24 GB cards. Reports of 4090 OOMs are plausible for this launcher, especially at 1440px, with full Lens, or with MXFP4 disabled.

## Contributing

Contributions are welcome, especially reports and fixes for:

- Windows support
- non-5090 NVIDIA GPUs
- lower-VRAM profiles
- better model download/progress reporting
- cleaner defaults for Lens, Lens-Turbo, and Lens-Base

Windows reports are especially useful. Please include the install log, PyTorch version, whether CUDA is available, and the GPU name printed by the installer self-test.

## HTTP API

When the app is running, use the URL shown by Pinokio as `BASE_URL`.

### Curl

```bash
curl -X POST "$BASE_URL/api/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
    "repo_id": "microsoft/Lens-Turbo",
    "base_resolution": 1024,
    "aspect_ratio": "1:1",
    "steps": 4,
    "cfg": 1.0,
    "seed": 42,
    "random_seed": false,
    "offload": true
  }'

curl "$BASE_URL/api/jobs/<job_id>"
```

### Python

```python
import requests

base_url = "http://127.0.0.1:7860"
payload = {
    "prompt": "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
    "repo_id": "microsoft/Lens-Turbo",
    "base_resolution": 1024,
    "aspect_ratio": "1:1",
    "steps": 4,
    "cfg": 1.0,
    "seed": 42,
    "random_seed": False,
    "offload": True,
}
started = requests.post(f"{base_url}/api/generate", json=payload, timeout=None).json()
job_id = started["job_id"]

while True:
    job = requests.get(f"{base_url}/api/jobs/{job_id}", timeout=10).json()
    print(job["status"], job.get("cache_percent"), job.get("elapsed_seconds"))
    if job["status"] in {"succeeded", "failed"}:
        break

print(job["images"])
```

### JavaScript

```javascript
const baseUrl = "http://127.0.0.1:7860"
const started = await fetch(`${baseUrl}/api/generate`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    prompt: "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
    repo_id: "microsoft/Lens-Turbo",
    base_resolution: 1024,
    aspect_ratio: "1:1",
    steps: 4,
    cfg: 1.0,
    seed: 42,
    random_seed: false,
    offload: true
  })
}).then((res) => res.json())

let job
do {
  await new Promise((resolve) => setTimeout(resolve, 1500))
  job = await fetch(`${baseUrl}/api/jobs/${started.job_id}`).then((res) => res.json())
  console.log(job.status, job.cache_percent, job.elapsed_seconds)
} while (!["succeeded", "failed"].includes(job.status))

console.log(job.images)
```

Set `random_seed` to `true` and omit `seed` to let the server generate a reproducible random seed for the job. `POST /api/generate` returns immediately with a `job_id`. Poll `GET /api/jobs/<job_id>` for `status`, `payload.seed`, `cache_bytes`, `expected_bytes`, `cache_percent`, `elapsed_seconds`, `log_tail`, `images`, and `returncode`. The same live job log is also streamed to the Pinokio terminal.

## CLI

From the app folder with the launcher environment active:

```bash
python inference.py \
  --repo_id microsoft/Lens-Turbo \
  --prompt "A cinematic mountain lake at sunrise, soft mist, detailed reflections" \
  --base_resolution 1024 --aspect_ratio 1:1 \
  --steps 4 --cfg 1.0 --seed 42 \
  --offload \
  --out ./outputs/manual
```
