from __future__ import annotations

import argparse
import html
import importlib.util
import json
import mimetypes
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "pinokio-demo"

REPOS = {
    "microsoft/Lens-Turbo": {"steps": 4, "cfg": 1.0},
    "microsoft/Lens": {"steps": 20, "cfg": 5.0},
    "microsoft/Lens-Base": {"steps": 50, "cfg": 5.0},
}
ASPECTS = ("1:2", "9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9", "2:1")
DTYPES = ("bfloat16", "float16", "float32")
MAX_SEED = 2**31 - 1
EXPECTED_REPO_BYTES = {
    "microsoft/Lens-Turbo": 30_527_846_300,
    "microsoft/Lens": 30_527_846_300,
    "microsoft/Lens-Base": 30_527_846_300,
}
LOG_TAIL_CHARS = 80_000
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def _str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, list):
        return _str(value[0] if value else None, default)
    return str(value)


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).lower() in {"1", "true", "yes", "on"}


def _int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        out = int(_str(value, str(default)))
    except ValueError:
        out = default
    return max(minimum, min(maximum, out))


def _float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        out = float(_str(value, str(default)))
    except ValueError:
        out = default
    return max(minimum, min(maximum, out))


def normalize_payload(data: dict[str, Any]) -> dict[str, Any]:
    repo_id = _str(data.get("repo_id"), "microsoft/Lens-Turbo")
    if repo_id not in REPOS:
        repo_id = "microsoft/Lens-Turbo"
    defaults = REPOS[repo_id]

    aspect_ratio = _str(data.get("aspect_ratio"), "1:1")
    if aspect_ratio not in ASPECTS:
        aspect_ratio = "1:1"

    dtype = _str(data.get("dtype"), "bfloat16")
    if dtype not in DTYPES:
        dtype = "bfloat16"

    base_resolution = _int(data.get("base_resolution"), 1024, 1024, 1440)
    if base_resolution not in (1024, 1440):
        base_resolution = 1024

    seed_raw = _str(data.get("seed"), "").strip()
    random_seed = _bool(data.get("random_seed"), seed_raw == "")
    seed = None
    if random_seed and seed_raw:
        seed = _int(seed_raw, 42, 0, MAX_SEED)
    elif random_seed:
        seed = secrets.randbelow(MAX_SEED + 1)
    elif seed_raw:
        seed = _int(seed_raw, 42, 0, MAX_SEED)

    return {
        "prompt": _str(data.get("prompt"), "").strip(),
        "repo_id": repo_id,
        "base_resolution": base_resolution,
        "aspect_ratio": aspect_ratio,
        "steps": _int(data.get("steps"), defaults["steps"], 1, 200),
        "cfg": _float(data.get("cfg"), defaults["cfg"], 0.0, 20.0),
        "seed": seed,
        "random_seed": random_seed,
        "dtype": dtype,
        "offload": _bool(data.get("offload"), True),
        "disable_mxfp4": _bool(data.get("disable_mxfp4"), False),
        "hf_token": _str(data.get("hf_token"), "").strip(),
    }


def build_command(payload: dict[str, Any], out_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        "inference.py",
        "--repo_id",
        payload["repo_id"],
        "--prompt",
        payload["prompt"],
        "--base_resolution",
        str(payload["base_resolution"]),
        "--aspect_ratio",
        payload["aspect_ratio"],
        "--steps",
        str(payload["steps"]),
        "--cfg",
        str(payload["cfg"]),
        "--n",
        "1",
        "--out",
        str(out_dir),
        "--dtype",
        payload["dtype"],
    ]
    if payload["seed"] is not None:
        cmd.extend(["--seed", str(payload["seed"])])
    if payload["offload"]:
        cmd.append("--offload")
    if payload["disable_mxfp4"]:
        cmd.append("--disable_mxfp4")
    return cmd


def sanitize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "hf_token"}


def cache_dir_for_repo(repo_id: str) -> Path:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))


def hf_transfer_available() -> bool:
    try:
        return importlib.util.find_spec("hf_transfer") is not None
    except (ImportError, ValueError):
        return False


def directory_size(path: Path) -> int:
    total = 0
    seen: set[tuple[int, int] | str] = set()
    if not path.exists():
        return total
    # Hugging Face snapshots use symlinks into blobs/. Count the real blob once
    # so progress does not show 2x after a model finishes downloading.
    scan_root = path / "blobs" if (path / "blobs").is_dir() else path
    for root, _dirs, files in os.walk(scan_root):
        for name in files:
            file_path = Path(root) / name
            try:
                stat = file_path.stat()
            except OSError:
                continue
            try:
                key: tuple[int, int] | str = (stat.st_dev, stat.st_ino)
            except AttributeError:
                key = str(file_path.resolve())
            if key in seen:
                continue
            seen.add(key)
            total += stat.st_size
    return total


def append_job_log(job_id: str, text: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["log"] = (job.get("log", "") + text)[-LOG_TAIL_CHARS:]


def set_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(updates)


def active_job() -> dict[str, Any] | None:
    with JOBS_LOCK:
        for job in JOBS.values():
            if job.get("status") in {"queued", "running"}:
                return dict(job)
    return None


def job_snapshot(job_id: str) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return None
        snap = dict(job)
    payload = snap.get("payload", {})
    repo_id = payload.get("repo_id", "microsoft/Lens-Turbo")
    expected = EXPECTED_REPO_BYTES.get(repo_id)
    cache_bytes = directory_size(cache_dir_for_repo(repo_id))
    if expected:
        snap["expected_bytes"] = expected
        snap["raw_cache_bytes"] = cache_bytes
        snap["cache_bytes"] = min(cache_bytes, expected)
        snap["cache_percent"] = min(100.0, round((cache_bytes / expected) * 100, 1))
    started_at = snap.get("started_at")
    finished_at = snap.get("finished_at")
    if started_at:
        snap["elapsed_seconds"] = round((finished_at or time.time()) - started_at, 1)
    snap["ok"] = snap.get("status") == "succeeded"
    snap["log_tail"] = snap.get("log", "").replace("\r", "\n")
    snap.pop("log", None)
    return snap


def start_generation_job(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload["prompt"]:
        raise ValueError("Prompt is required.")

    current = active_job()
    if current:
        raise RuntimeError(f"Job {current['id']} is already running.")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    job_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
    out_dir = OUTPUT_ROOT / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(payload, out_dir)

    job = {
        "id": job_id,
        "status": "queued",
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "returncode": None,
        "command": cmd,
        "payload": sanitize_payload(payload),
        "output_dir": str(out_dir),
        "images": [],
        "error": None,
        "log": "",
    }
    with JOBS_LOCK:
        JOBS[job_id] = job

    thread = threading.Thread(target=run_generation_worker, args=(job_id, payload, out_dir, cmd), daemon=True)
    thread.start()
    return job


def run_generation_worker(job_id: str, payload: dict[str, Any], out_dir: Path, cmd: list[str]) -> None:
    env = os.environ.copy()
    if hf_transfer_available():
        env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    else:
        env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if payload["hf_token"]:
        env["HF_TOKEN"] = payload["hf_token"]

    (out_dir / "command.json").write_text(
        json.dumps({"command": cmd, "payload": sanitize_payload(payload)}, indent=2),
        encoding="utf-8",
    )
    log_path = out_dir / "run.log"
    repo_id = payload["repo_id"]
    intro = (
        f"[Lens] Job {job_id} queued for {repo_id}\n"
        f"[Lens] First run may download about {EXPECTED_REPO_BYTES.get(repo_id, 0) / 1024 ** 3:.1f} GiB into the Hugging Face cache.\n"
        f"[Lens] Command: {' '.join(cmd)}\n\n"
    )
    set_job(job_id, status="running", started_at=time.time())
    append_job_log(job_id, intro)
    sys.stdout.write(intro)
    sys.stdout.flush()

    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
            log_file.write(intro)
            log_file.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read(1)
                if chunk:
                    log_file.write(chunk)
                    log_file.flush()
                    append_job_log(job_id, chunk)
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                elif proc.poll() is not None:
                    break
            returncode = proc.wait()

        images = [
            "/outputs/" + urllib.parse.quote(str(path.relative_to(OUTPUT_ROOT)).replace(os.sep, "/"))
            for path in sorted(out_dir.glob("*.png"))
        ]
        status = "succeeded" if returncode == 0 and images else "failed"
        trailer = f"\n[Lens] Job {job_id} finished with return code {returncode}.\n"
        if not images:
            trailer += "[Lens] No PNG output was found in the job output folder.\n"
        append_job_log(job_id, trailer)
        sys.stdout.write(trailer)
        sys.stdout.flush()
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write(trailer)
        set_job(
            job_id,
            status=status,
            finished_at=time.time(),
            returncode=returncode,
            images=images,
            error=None if status == "succeeded" else "Generation failed or produced no image.",
        )
    except Exception as exc:
        text = f"\n[Lens] Job {job_id} failed before completion: {exc!r}\n"
        append_job_log(job_id, text)
        sys.stdout.write(text)
        sys.stdout.flush()
        set_job(
            job_id,
            status="failed",
            finished_at=time.time(),
            returncode=1,
            error=repr(exc),
        )


def run_selftest() -> dict[str, Any]:
    try:
        import diffusers
        import torch
        import transformers
        import lens

        device = None
        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
        return {
            "ok": True,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": device,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "lens": getattr(lens, "__name__", "lens"),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": repr(exc),
        }


def form_value(payload: dict[str, Any], name: str) -> str:
    return html.escape(str(payload.get(name, "")), quote=True)


def selected(payload: dict[str, Any], name: str, value: Any) -> str:
    return " selected" if str(payload.get(name)) == str(value) else ""


def checked(payload: dict[str, Any], name: str) -> str:
    return " checked" if payload.get(name) else ""


def render_page(
    payload: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> bytes:
    payload = payload or normalize_payload({})
    repo_options = "\n".join(
        f'<option value="{html.escape(repo)}"{selected(payload, "repo_id", repo)}>{html.escape(repo)}</option>'
        for repo in REPOS
    )
    aspect_options = "\n".join(
        f'<option value="{ratio}"{selected(payload, "aspect_ratio", ratio)}>{ratio}</option>'
        for ratio in ASPECTS
    )
    dtype_options = "\n".join(
        f'<option value="{dtype}"{selected(payload, "dtype", dtype)}>{dtype}</option>'
        for dtype in DTYPES
    )

    images = ""
    status = ""
    logs = ""
    if result:
        tone = "ok" if result.get("ok") else "bad"
        status = f'<section class="status {tone}">Return code: {result.get("returncode")}</section>'
        images = "".join(
            f'<a class="image" href="{src}" target="_blank"><img src="{src}" alt="Generated image"></a>'
            for src in result.get("images", [])
        )
        if images:
            images = f'<section class="gallery">{images}</section>'
        log_text = (result.get("stdout", "") + "\n" + result.get("stderr", "")).strip()
        if log_text:
            logs = f"<details open><summary>Logs</summary><pre>{html.escape(log_text[-12000:])}</pre></details>"
    job_attr = html.escape(job_id or "", quote=True)
    job_hidden = "" if job_id else " hidden"

    body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Lens</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #111312;
      --panel: #1b1f1d;
      --line: #3a413d;
      --text: #f3f5f4;
      --muted: #aab3ae;
      --accent: #4fb4ff;
      --accent2: #ffd166;
      --ok: #2ec4b6;
      --bad: #ff6b6b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{
      width: min(1160px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 24px 0 40px;
    }}
    header {{
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 14px;
      margin-bottom: 18px;
    }}
    h1 {{
      font-size: 28px;
      line-height: 1.1;
      margin: 0;
      font-weight: 720;
    }}
    .meta {{ color: var(--muted); }}
    form {{
      display: grid;
      grid-template-columns: minmax(260px, 1.35fr) minmax(260px, 0.65fr);
      gap: 14px;
      align-items: start;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }}
    label {{
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-weight: 620;
    }}
    textarea, input, select {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0f1110;
      color: var(--text);
      padding: 10px 11px;
      font: inherit;
    }}
    textarea {{ min-height: 168px; resize: vertical; }}
    .checks {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      margin-top: 12px;
    }}
    .check-option {{
      display: grid;
      gap: 4px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px 10px;
      background: #111412;
    }}
    .check-option.warn {{
      border-color: color-mix(in srgb, var(--accent2) 48%, var(--line));
    }}
    .check {{
      display: flex;
      align-items: center;
      gap: 9px;
      color: var(--text);
      font-weight: 540;
    }}
    .check input {{ width: 18px; height: 18px; }}
    .help-badge {{
      display: inline-grid;
      place-items: center;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      border: 1px solid var(--accent2);
      color: var(--accent2);
      font-size: 12px;
      font-weight: 800;
      cursor: help;
    }}
    .option-note {{
      color: var(--accent2);
      font-size: 12px;
      line-height: 1.35;
      padding-left: 27px;
    }}
    .seed-row {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 8px;
    }}
    .actions {{
      display: flex;
      gap: 10px;
      margin-top: 14px;
    }}
    button {{
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #061018;
      padding: 10px 14px;
      font-weight: 760;
      cursor: pointer;
    }}
    button.secondary {{
      background: transparent;
      color: var(--text);
      border: 1px solid var(--line);
    }}
    .status {{
      margin: 16px 0;
      border-radius: 8px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      background: var(--panel);
    }}
    .status.ok {{ border-color: var(--ok); }}
    .status.bad {{ border-color: var(--bad); }}
    .job-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 10px;
      margin-top: 10px;
    }}
    .metric {{
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      background: #111412;
      min-height: 58px;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 2px;
    }}
    .meter {{
      margin-top: 10px;
      height: 9px;
      border-radius: 999px;
      background: #0d0f0e;
      border: 1px solid var(--line);
      overflow: hidden;
    }}
    .meter > span {{
      display: block;
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--ok));
      transition: width 160ms ease;
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 14px;
      margin-top: 16px;
    }}
    .image {{
      display: block;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      background: #0d0f0e;
    }}
    img {{ width: 100%; display: block; }}
    details {{
      margin-top: 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 10px 12px;
    }}
    pre {{
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      color: #d8ddda;
      margin: 12px 0 0;
      max-height: 520px;
      overflow: auto;
    }}
    @media (max-width: 820px) {{
      form, .grid, .job-grid {{ grid-template-columns: 1fr; }}
      header {{ align-items: start; flex-direction: column; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Lens</h1>
      <div class="meta">Text-to-image demo</div>
    </header>
    <form method="post" action="/generate">
      <section class="panel">
        <label>Prompt
          <textarea name="prompt" required>{html.escape(payload["prompt"] or "A cinematic mountain lake at sunrise, soft mist, detailed reflections")}</textarea>
        </label>
        <div class="actions">
          <button type="submit">Generate</button>
          <button class="secondary" type="reset">Reset</button>
        </div>
      </section>
      <section class="panel">
        <div class="grid">
          <label>Model
            <select id="repo" name="repo_id">{repo_options}</select>
          </label>
          <label>Aspect
            <select name="aspect_ratio">{aspect_options}</select>
          </label>
          <label>Base
            <select name="base_resolution">
              <option value="1024"{selected(payload, "base_resolution", 1024)}>1024</option>
              <option value="1440"{selected(payload, "base_resolution", 1440)}>1440</option>
            </select>
          </label>
          <label>Dtype
            <select name="dtype">{dtype_options}</select>
          </label>
          <label>Steps
            <input id="steps" name="steps" type="number" min="1" max="200" value="{form_value(payload, "steps")}">
          </label>
          <label>CFG
            <input id="cfg" name="cfg" type="number" min="0" max="20" step="0.1" value="{form_value(payload, "cfg")}">
          </label>
          <label>Seed
            <div class="seed-row">
              <input id="seed" name="seed" type="number" min="0" max="{MAX_SEED}" value="{'' if payload["seed"] is None else form_value(payload, "seed")}">
              <button id="randomize-seed" class="secondary" type="button">Randomize</button>
            </div>
          </label>
          <label>HF token
            <input name="hf_token" type="password" autocomplete="off">
          </label>
        </div>
        <div class="checks">
          <div class="check-option warn" title="Uses diffusers CPU offload. On the Linux RTX 5090 test system this can still peak around 30 GB VRAM.">
            <input type="hidden" name="offload" value="false">
            <label class="check"><input name="offload" type="checkbox" value="true"{checked(payload, "offload")}> CPU offload <span class="help-badge" aria-label="CPU offload VRAM note" title="On the Linux RTX 5090 test system this can still peak around 30 GB VRAM.">?</span></label>
            <div class="option-note">Tested RTX 5090 note: this mode can still peak around 30 GB VRAM.</div>
          </div>
          <div class="check-option warn" title="Dequantizes the GPT-OSS text encoder out of MXFP4. This can exceed the 5090's 32 GB VRAM.">
            <input type="hidden" name="disable_mxfp4" value="false">
            <label class="check"><input name="disable_mxfp4" type="checkbox" value="true"{checked(payload, "disable_mxfp4")}> Disable MXFP4 <span class="help-badge" aria-label="MXFP4 VRAM warning" title="This can push VRAM well beyond the 5090's 32 GB. Leave off on RTX 5090 first.">?</span></label>
            <div class="option-note">Warning: dequantized GPT-OSS can push VRAM well beyond 32 GB.</div>
          </div>
          <div class="check-option">
            <input type="hidden" name="random_seed" value="false">
            <label class="check"><input id="random_seed" name="random_seed" type="checkbox" value="true"{checked(payload, "random_seed")}> Random seed</label>
          </div>
        </div>
      </section>
    </form>
    {status}
    <section id="job" class="status" data-job-id="{job_attr}"{job_hidden}>
      <strong id="job-title">Generation status</strong>
      <div class="job-grid">
        <div class="metric"><span>State</span><div id="job-state">Idle</div></div>
        <div class="metric"><span>Elapsed</span><div id="job-elapsed">0s</div></div>
        <div class="metric"><span>Seed</span><div id="job-seed">Waiting</div></div>
        <div class="metric"><span>Cache</span><div id="job-cache">Checking</div></div>
        <div class="metric"><span>Output</span><div id="job-output">Waiting</div></div>
      </div>
      <div class="meter"><span id="job-bar"></span></div>
      <section id="job-gallery" class="gallery"></section>
      <details open><summary>Live log</summary><pre id="job-log"></pre></details>
    </section>
    {images}
    {logs}
  </main>
  <script>
    const defaults = {json.dumps(REPOS)};
    const initialJobId = {json.dumps(job_id)};
    const repo = document.getElementById("repo");
    const steps = document.getElementById("steps");
    const cfg = document.getElementById("cfg");
    const seed = document.getElementById("seed");
    const randomSeed = document.getElementById("random_seed");
    const randomizeSeed = document.getElementById("randomize-seed");
    const form = document.querySelector("form");
    const jobPanel = document.getElementById("job");
    const jobState = document.getElementById("job-state");
    const jobElapsed = document.getElementById("job-elapsed");
    const jobSeed = document.getElementById("job-seed");
    const jobCache = document.getElementById("job-cache");
    const jobOutput = document.getElementById("job-output");
    const jobBar = document.getElementById("job-bar");
    const jobLog = document.getElementById("job-log");
    const jobGallery = document.getElementById("job-gallery");

    function formatBytes(value) {{
      if (!value) return "0 B";
      const units = ["B", "KiB", "MiB", "GiB"];
      let next = Number(value);
      let idx = 0;
      while (next >= 1024 && idx < units.length - 1) {{
        next /= 1024;
        idx += 1;
      }}
      return `${{next.toFixed(idx === 0 ? 0 : 1)}} ${{units[idx]}}`;
    }}

    function makeSeed() {{
      const values = new Uint32Array(1);
      crypto.getRandomValues(values);
      return values[0] & 0x7fffffff;
    }}

    function setRandomSeed() {{
      seed.value = makeSeed();
    }}

    function syncSeedControls() {{
      seed.readOnly = randomSeed.checked;
      randomizeSeed.disabled = !randomSeed.checked;
      if (randomSeed.checked && !seed.value) setRandomSeed();
    }}

    function showJob(job) {{
      jobPanel.hidden = false;
      jobPanel.classList.toggle("ok", job.status === "succeeded");
      jobPanel.classList.toggle("bad", job.status === "failed");
      jobPanel.dataset.jobId = job.id;
      jobState.textContent = job.status || "running";
      jobElapsed.textContent = `${{job.elapsed_seconds || 0}}s`;
      jobSeed.textContent = job.payload && job.payload.seed !== null && job.payload.seed !== undefined ? job.payload.seed : "None";
      if (job.expected_bytes) {{
        jobCache.textContent = `${{formatBytes(job.cache_bytes)}} / ${{formatBytes(job.expected_bytes)}} (${{job.cache_percent}}%)`;
        jobBar.style.width = `${{Math.max(0, Math.min(100, job.cache_percent || 0))}}%`;
      }} else {{
        jobCache.textContent = "Unknown";
        jobBar.style.width = "0%";
      }}
      jobOutput.textContent = job.images && job.images.length ? `${{job.images.length}} image` : "Waiting";
      jobLog.textContent = job.log_tail || "";
      jobLog.scrollTop = jobLog.scrollHeight;
      jobGallery.innerHTML = "";
      for (const src of job.images || []) {{
        const link = document.createElement("a");
        link.className = "image";
        link.href = src;
        link.target = "_blank";
        const img = document.createElement("img");
        img.src = src;
        img.alt = "Generated image";
        link.appendChild(img);
        jobGallery.appendChild(link);
      }}
    }}

    async function pollJob(jobId) {{
      while (jobId) {{
        const response = await fetch(`/api/jobs/${{encodeURIComponent(jobId)}}`, {{ cache: "no-store" }});
        const job = await response.json();
        showJob(job);
        if (job.status === "succeeded" || job.status === "failed") break;
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }}
    }}

    form.addEventListener("submit", async (event) => {{
      event.preventDefault();
      jobPanel.hidden = false;
      jobState.textContent = "Submitting";
      jobElapsed.textContent = "0s";
      if (randomSeed.checked) setRandomSeed();
      jobSeed.textContent = seed.value || "Waiting";
      jobCache.textContent = "Checking";
      jobOutput.textContent = "Waiting";
      jobLog.textContent = "";
      jobGallery.innerHTML = "";
      jobPanel.classList.remove("ok", "bad");
      const response = await fetch("/api/generate", {{
        method: "POST",
        body: new URLSearchParams(new FormData(form)),
      }});
      const data = await response.json();
      if (!response.ok || !data.job_id) {{
        showJob({{
          id: "",
          status: "failed",
          elapsed_seconds: 0,
          images: [],
          log_tail: data.error || "Unable to start generation.",
        }});
        return;
      }}
      pollJob(data.job_id);
    }});

    repo.addEventListener("change", () => {{
      const next = defaults[repo.value];
      if (next) {{
        steps.value = next.steps;
        cfg.value = next.cfg;
      }}
    }});
    randomSeed.addEventListener("change", syncSeedControls);
    randomizeSeed.addEventListener("click", setRandomSeed);
    syncSeedControls();
    if (initialJobId) pollJob(initialJobId);
  </script>
</body>
</html>"""
    return body.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "LensPinokio/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()

    def parse_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        if "application/json" in ctype:
            return json.loads(raw.decode("utf-8") or "{}")
        parsed = urllib.parse.parse_qs(raw.decode("utf-8"), keep_blank_values=True)
        return {key: values[-1] if values else "" for key, values in parsed.items()}

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/health":
            self.send_json({"ok": True})
            return
        if path == "/api/selftest":
            self.send_json(run_selftest())
            return
        if path.startswith("/api/jobs/"):
            job_id = urllib.parse.unquote(path[len("/api/jobs/"):])
            snap = job_snapshot(job_id)
            if not snap:
                self.send_json({"ok": False, "error": "Job not found."}, status=404)
                return
            self.send_json(snap)
            return
        if path.startswith("/outputs/"):
            self.serve_output(path)
            return
        self.send_bytes(render_page(), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            data = self.parse_body()
            payload = normalize_payload(data)
            job = start_generation_job(payload)
            if path == "/api/generate":
                self.send_json({"ok": True, "job_id": job["id"]}, status=202)
                return
            self.send_bytes(render_page(payload, job_id=job["id"]), "text/html; charset=utf-8")
            return
        except Exception as exc:
            payload = normalize_payload({})
            result = {
                "ok": False,
                "returncode": 1,
                "error": str(exc),
                "images": [],
                "stdout": "",
                "stderr": repr(exc),
            }

        if path == "/api/generate":
            self.send_json(result, status=409 if "already running" in result["error"] else 400)
            return
        self.send_bytes(render_page(payload, result), "text/html; charset=utf-8")

    def send_json(self, obj: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(obj, indent=2).encode("utf-8")
        self.send_bytes(body, "application/json; charset=utf-8", status=status)

    def serve_output(self, path: str) -> None:
        rel = urllib.parse.unquote(path[len("/outputs/"):])
        target = (OUTPUT_ROOT / rel).resolve()
        try:
            target.relative_to(OUTPUT_ROOT.resolve())
        except ValueError:
            self.send_error(404)
            return
        if not target.exists() or not target.is_file():
            self.send_error(404)
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_bytes(target.read_bytes(), ctype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Running on {url}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
