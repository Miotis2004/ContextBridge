"""Native Studio Qwen4 smoke test and shared single-request backend."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

from e003e import NAME, probe

DISK = Path("/Volumes/Samsung 970 EVO Plus")
MODELS = DISK / "AI/Models/LMStudio/mlx-community"


def infer(prompt, limit=32, root=MODELS):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = dict(experiment="E003F", model=NAME, status="failed", max_tokens=limit,
                  memory=[], stage="preflight")
    start = perf_counter()
    try:
        with redirect_stdout(sys.stderr):
            path = (Path(root) / NAME).resolve(strict=True)
            config = path / "config.json"
            check = probe(config)
            report["probe"] = check
            if check["status"] != "config_resolved":
                raise ValueError(check.get("error", "Config check failed"))
            if not any(path.glob("*.safetensors")):
                raise ValueError("Missing local weights")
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
            model, processor = load(str(path), lazy=True, trust_remote_code=False)
            mark("after_lazy_load")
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
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=MODELS)
    args = parser.parse_args()
    result = infer("Reply with the single word READY.", root=args.root)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["status"] != "generated"))
