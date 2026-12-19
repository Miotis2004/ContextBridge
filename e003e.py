"""E003E: resolve the original Qwen4 config with standalone MLX-VLM."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys

from e003c import NAME


def package_info():
    packages = {}
    for name in ("mlx-vlm", "mlx", "mlx-lm", "transformers"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def storage_hints():
    """Report source references only. A hit is not a compatibility result."""
    dist = metadata.distribution("mlx-vlm")
    hits = {}
    for file in dist.files or ():
        name = str(file)
        if not (name.startswith("mlx_vlm/") and name.endswith(".py")
                and ("qwen4" in name or name == "mlx_vlm/utils.py" or "ple_storage" in name)):
            continue
        path = Path(dist.locate_file(file))
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            markers = [m for m in ("ple_storage", "external_ple", "mmap", "ngram_embedding")
                       if m in text.lower()]
            if markers:
                hits[name] = markers
    return hits


def registry():
    from mlx_vlm.utils import get_model_and_args
    return get_model_and_args


def probe(path, resolver_factory=registry):
    result = dict(experiment="E003E", model=NAME, packages=package_info(),
                  python=platform.python_version(), machine=platform.machine(),
                  weights_loaded=False, inference_tested=False, status="failed")
    stage = "read_config"
    try:
        original = path.read_bytes()
        cfg = json.loads(original)
        result["config_sha256"] = hashlib.sha256(original).hexdigest()
        stage = "validate_config"
        if cfg.get("model_type") != "qwen4_moe" or cfg.get("model_file"):
            raise ValueError("Expected built-in qwen4_moe without a custom model_file")
        text = cfg["text_config"]
        keys = ("model_type", "num_hidden_layers", "num_key_value_heads",
                "head_dim", "max_position_embeddings", "mtp_num_hidden_layers")
        result["text_config"] = {k: text.get(k) for k in keys}
        result["ple_storage_declared"] = bool(text.get("ple_storage"))
        stage = "import_registry"
        resolve = resolver_factory()
        stage = "resolve_architecture"
        # No checkpoint directory is ever passed to the backend.
        module, normalized = resolve(config=deepcopy(cfg))
        result.update(module=module.__name__, normalized_type=str(normalized))
        if not isinstance(module.Model, type):
            raise TypeError("No Model class")
        stage = "parse_model_config"
        parsed = module.ModelConfig.from_dict(deepcopy(cfg))
        result["parsed_class"] = type(parsed).__name__
        stage = "compare_geometry"
        obj = parsed.text_config
        observed = {k: obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
                    for k in keys}
        result["parsed_text_config"] = observed
        mismatches = [k for k in keys[1:5] if text.get(k) is None or observed[k] != text[k]]
        if mismatches:
            raise ValueError("Core geometry mismatch: " + ", ".join(mismatches))
        stage = "verify_config"
        if path.read_bytes() != original:
            raise ValueError("Configuration changed during probe")
        result["status"] = "config_resolved"
        result["config_unchanged"] = True
    except Exception as exc:
        result.update(failed_stage=stage, error=f"{type(exc).__name__}: {exc}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("CONTEXTBRIDGE_MODELS"))
    args = parser.parse_args()
    if not args.root:
        parser.error("Pass --root or set CONTEXTBRIDGE_MODELS")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with redirect_stdout(sys.stderr):
        report = probe(Path(args.root).expanduser() / NAME / "config.json")
        try:
            report["source_hints"] = storage_hints()
        except (OSError, UnicodeError, metadata.PackageNotFoundError) as exc:
            report["source_scan_error"] = str(exc)
    print(report["status"], report.get("error", ""), file=sys.stderr)
    print(json.dumps(report, indent=2))
    return int(report["status"] != "config_resolved")


if __name__ == "__main__":
    raise SystemExit(main())
