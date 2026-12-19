"""Native Studio Qwen4 smoke test and shared single-request backend."""
import argparse
from contextlib import redirect_stdout
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

from e003e import NAME, probe

DISK = Path("/Volumes/Samsung 970 EVO Plus")
MODELS = DISK / "AI/Models/LMStudio/mlx-community"


def verify_checkpoint(path):
    pins = json.loads(Path(__file__).with_name("e003f_pins.json").read_text())
    found = set()
    for file in path.rglob("*"):
        if file.is_symlink():
            raise ValueError(f"Symlink in pinned checkpoint: {file.name}")
        if file.suffix.lower() != ".py" and not file.name.lower().endswith("config.json"):
            continue
        name = file.relative_to(path).as_posix()
        if name not in pins or not file.is_file() or file.stat().st_size > 8*1024**2:
            raise ValueError(f"Unexpected checkpoint file: {name}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != pins[name]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
        found.add(name)
    if found != set(pins):
        raise ValueError(f"Missing pinned files: {sorted(set(pins)-found)}")
    return len(found)


def checkpoint_dependencies():
    versions = {}
    errors = []
    for package in ("tiktoken", "xgrammar"):
        try:
            import_module(package)
            versions[package] = metadata.version(package)
        except Exception as exc:
            errors.append(f"{package}: {type(exc).__name__}: {exc}")
    if errors:
        raise ImportError("Check requirements-e003f.txt. " + " | ".join(errors))
    return versions


def inventory(parameters):
    """Logical tensor sizes only. Never evaluate lazy arrays."""
    from e003d import classify
    groups = {}
    tables = []
    for name, array in parameters:
        kind = classify(name.rsplit(".", 1)[0])
        groups[kind] = groups.get(kind, 0) + array.nbytes
        if kind == "ngram":
            tables.append(dict(name=name, shape=list(array.shape), dtype=str(array.dtype),
                               logical_bytes=array.nbytes))
    if not groups:
        raise ValueError("No model parameters found")
    return dict(logical_bytes=sum(groups.values()), by_component_bytes=groups,
                ngram_parameters=tables)


def infer(prompt, limit=32, root=MODELS, *, allow_pinned_code=False, inspect_only=False):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = dict(experiment="E003F", model=NAME, status="failed", max_tokens=limit,
                  memory=[], stage="preflight")
    start = perf_counter()
    try:
        with redirect_stdout(sys.stderr):
            path = (Path(root) / NAME).resolve(strict=True)
            config = path / "config.json"
            if allow_pinned_code:
                report["stage"] = "verify_pins"
                report["verified_files"] = verify_checkpoint(path)
            report["stage"] = "config_probe"
            check = probe(config)
            report["probe"] = check
            if check["status"] != "config_resolved":
                raise ValueError(check.get("error", "Config check failed"))
            if not any(path.glob("*.safetensors")):
                raise ValueError("Missing local weights")
            if allow_pinned_code:
                report["stage"] = "checkpoint_dependencies"
                report["checkpoint_dependencies"] = checkpoint_dependencies()
            report["stage"] = "imports"
            import mlx.core as mx
            from mlx_vlm import load, generate
            from mlx_vlm.prompt_utils import apply_chat_template

            def mark(stage):
                report["memory"].append(dict(
                    stage=stage, elapsed_s=perf_counter()-start,
                    mlx_active_bytes=mx.get_active_memory(),
                    mlx_peak_bytes=mx.get_peak_memory(),
                    max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

            mx.reset_peak_memory()
            mark("before_load")
            report["stage"] = "lazy_load"
            model, processor = load(str(path), lazy=True, trust_remote_code=allow_pinned_code)
            mark("after_lazy_load")
            if inspect_only:
                from mlx.utils import tree_flatten
                report["stage"] = "inventory"
                report["parameters"] = inventory(tree_flatten(model.parameters()))
                mark("after_inventory")
                report.update(status="inspected", stage="complete")
                return report
            report["stage"] = "format"
            formatted = apply_chat_template(processor, json.loads(config.read_text()),
                                            prompt, num_images=0)
            report["stage"] = "generate"
            result = generate(model, processor, formatted, max_tokens=limit,
                              temperature=0.0, verbose=False)
            mark("after_generate")
            report["text"] = result if isinstance(result, str) else result.text
            for key in ("prompt_tokens", "generation_tokens", "prompt_tps", "generation_tps"):
                value = getattr(result, key, None)
                if value is not None:
                    report[key] = float(value) if key.endswith("tps") else int(value)
            if not report["text"].strip():
                raise ValueError("Empty completion")
            report.update(stage="complete", status="generated")
    except Exception as exc:
        if report["stage"] == "generate":
            try:
                mark("generate_failed")
            except Exception as diagnostic:
                report["memory_error"] = str(diagnostic)
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=MODELS)
    parser.add_argument("--allow-pinned-code", action="store_true",
                        help="Execute checkpoint Python after code and config hash checks")
    parser.add_argument("--inspect-only", action="store_true",
                        help="Inventory lazy parameters without generation or explicit evaluation")
    args = parser.parse_args()
    result = infer("Reply with the single word READY.", root=args.root,
                   allow_pinned_code=args.allow_pinned_code, inspect_only=args.inspect_only)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["status"] not in ("generated", "inspected")))
