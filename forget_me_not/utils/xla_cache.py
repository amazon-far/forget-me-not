"""Persistent XLA compilation cache that is shared through S3."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional

ENV = "HOLOSOMA_XLA_CACHE_S3"
REGION_ENV = "HOLOSOMA_XLA_CACHE_REGION"
LOCAL_ENV = "HOLOSOMA_XLA_CACHE_LOCAL"
PACKAGES = ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "nvidia-cudnn-cu12", "nvidia-nccl-cu12", "nvidia-cuda-runtime-cu12",
            "nvidia-cuda-nvcc-cu12", "warp-lang", "mujoco-mjx", "mujoco-warp", "mujoco")

_state: Dict[str, object] = {}
_lock = threading.Lock()


def _log(message: str) -> None:
    print(f"XLA_CACHE {message}", flush=True)
    try:
        from loguru import logger

        logger.info(f"XLA_CACHE {message}")
    except Exception:  # noqa: BLE001
        pass


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "-"


def _gpu() -> Dict[str, str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,count", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=60, check=True).stdout.strip().splitlines()
        name, driver, count = (part.strip() for part in out[0].split(","))
        return {"gpu": name, "driver": driver, "visible_gpus": count}
    except Exception as error:  # noqa: BLE001
        return {"gpu": f"unknown ({type(error).__name__})", "driver": "-", "visible_gpus": "-"}


def manifest() -> Dict[str, str]:
    """Return the library versions, the GPU, the driver and the commit that key the namespace."""
    out = {package: _version(package) for package in PACKAGES}
    out.update(_gpu())
    out["commit"] = os.environ.get("HOLOSOMA_GIT_COMMIT", os.environ.get("COMMIT", "unknown"))
    out["xla_flags"] = os.environ.get("XLA_FLAGS", "")
    return out


def namespace(fields: Dict[str, str]) -> str:
    text = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _sync(source: str, target: str, timeout: float) -> tuple[bool, float, str]:
    started = time.perf_counter()
    region = os.environ.get(REGION_ENV, "us-east-1")
    try:
        result = subprocess.run(["aws", "s3", "sync", "--only-show-errors", "--region", region, source, target], capture_output=True, text=True,
                                timeout=timeout)
        return result.returncode == 0, time.perf_counter() - started, (result.stderr or result.stdout)[-400:]
    except Exception as error:  # noqa: BLE001
        return False, time.perf_counter() - started, repr(error)[:400]


def _size(directory: Path) -> tuple[int, float]:
    files = [p for p in directory.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files) / 1e6


def start() -> Optional[str]:
    """Fill the local cache from S3 and point JAX and Warp at it. Return its path, None when off."""
    prefix = os.environ.get(ENV, "").rstrip("/")
    if not prefix:
        return None
    with _lock:
        if "local" in _state:
            return str(_state["local"])
        try:
            fields = manifest()
            name = namespace(fields)
            remote = f"{prefix}/{name}"
            # Use the same local path on every machine, the JAX cache key holds a directory in it
            local = Path(os.environ.get(LOCAL_ENV, str(Path.home() / "holosoma_xla_cache"))) / name
            (local / "xla").mkdir(parents=True, exist_ok=True)
            (local / "warp").mkdir(parents=True, exist_ok=True)
            (local / "manifest.json").write_text(json.dumps(fields, indent=1, sort_keys=True))
            ok, seconds, message = _sync(remote, str(local), timeout=1800)
            files, megabytes = _size(local / "xla")
            _log(f"namespace {name} ({fields['gpu']}, commit {fields['commit'][:12]}, jax {fields['jax']}): downloaded {'ok' if ok else 'FAILED'} in "
                 f"{seconds:.1f} s, {files} XLA entries ({megabytes:.0f} MB) in {local}" + ("" if ok else f": {message}"))
            import jax

            jax.config.update("jax_compilation_cache_dir", str(local / "xla"))
            jax.config.update("jax_persistent_cache_min_compile_time_secs", float(os.environ.get("HOLOSOMA_XLA_CACHE_MIN_S", "1.0")))
            try:
                # An earlier compile marks the cache as unused for the process, so reset that state
                from jax._src import compilation_cache

                if getattr(compilation_cache, "_cache_checked", False) and not getattr(compilation_cache, "_cache_used", False):
                    compilation_cache.reset_cache()
                    _log("JAX had compiled before the cache was set: its cache state was reset")
            except Exception as error:  # noqa: BLE001
                _log(f"could not check JAX's cache state ({error!r})")
            # Warp reads WARP_CACHE_PATH at warp.init(), so set it before
            os.environ["WARP_CACHE_PATH"] = str(local / "warp")
            import sys

            warp_context = sys.modules.get("warp._src.context") or sys.modules.get("warp.context")
            warp_ready = getattr(warp_context, "runtime", None) is not None
            if warp_ready:
                _log("Warp was initialized before the cache: its kernel cache stays local (only XLA's is shared)")
            _state.update(local=local, remote=remote, name=name, started=time.time(), published=0, warp_shared=not warp_ready,
                          requests=0, hits=0, saved_s=0.0)
            try:
                from jax import monitoring

                def on_event(event, **_):
                    if event == "/jax/compilation_cache/compile_requests_use_cache":
                        _state["requests"] = int(_state["requests"]) + 1
                    elif event == "/jax/compilation_cache/cache_hits":
                        _state["hits"] = int(_state["hits"]) + 1

                def on_duration(event, duration, **_):
                    if event == "/jax/compilation_cache/compile_time_saved_sec":
                        _state["saved_s"] = float(_state["saved_s"]) + float(duration)

                monitoring.register_event_listener(on_event)
                monitoring.register_event_duration_secs_listener(on_duration)
            except Exception as error:  # noqa: BLE001
                _log(f"no hit counts ({error!r})")
            return str(local)
        except Exception as error:  # noqa: BLE001
            _log(f"disabled ({error!r}): the run compiles as always")
            _state["local"] = None
            return None


def publish(blocking: bool = False, reason: str = "") -> Optional[threading.Thread]:
    local, remote = _state.get("local"), _state.get("remote")
    if not local or not remote:
        return None

    def run():
        files, megabytes = _size(Path(local) / "xla")
        ok, seconds, message = _sync(str(local), str(remote), timeout=3600)
        _state["published"] = int(_state.get("published", 0)) + 1
        _log(f"published ({reason}) {'ok' if ok else 'FAILED'} in {seconds:.1f} s: {files} XLA entries ({megabytes:.0f} MB) -> {remote}; "
             f"this process: {stats()}" + ("" if ok else f": {message}"))

    if blocking:
        run()
        return None
    thread = threading.Thread(target=run, name="xla-cache-publish", daemon=True)
    thread.start()
    _state["thread"] = thread
    return thread


def stats() -> str:
    return f"{_state.get('hits', 0)} hits of {_state.get('requests', 0)} cached compiles, {float(_state.get('saved_s', 0.0)):.0f} s of compile saved"


def finish(timeout: float = 600.0) -> None:
    thread = _state.get("thread")
    if isinstance(thread, threading.Thread) and thread.is_alive():
        thread.join(timeout)
    if _state.get("local"):
        publish(blocking=True, reason="end")
