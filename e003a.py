"""Read-only ContextBridge checkpoint inventory. No model imports or downloads."""
import argparse
from collections import Counter
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys


def inspect_model(path):
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    text = cfg.get("text_config", cfg)
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    overrides = Counter(
        (v.get("bits"), v.get("group_size"), v.get("mode"))
        for v in q.values() if isinstance(v, dict) and "bits" in v
    )
    files = sorted(path.glob("*.safetensors"))
    expected = set()
    for index in path.glob("*.safetensors.index.json"):
        data = json.loads(index.read_text(encoding="utf-8"))
        expected.update(data["weight_map"].values())
    present = {f.name for f in files if f.is_file()}
    keys = ("num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "max_position_embeddings", "mtp_num_hidden_layers")
    return dict(
        model_type=cfg.get("model_type"), architectures=cfg.get("architectures"),
        text_model_type=text.get("model_type"),
        geometry={k: text.get(k) for k in keys},
        declared_layers=Counter(text.get("layer_types") or []),
        quantization={k: q.get(k) for k in ("bits", "group_size", "mode")},
        overrides=[dict(bits=b, group_size=g, mode=m, entries=n)
                   for (b, g, m), n in overrides.items()],
        safetensors_files=len(present),
        safetensors_bytes=sum(f.stat().st_size for f in files if f.name in present),
        missing_shards=sorted(expected - present),
        weight_status=("missing indexed shards" if expected - present else
                       "files present" if present else "no safetensors found"),
        loader_status="untested",
    )


def inventory(root):
    records = []
    for path in sorted(root.iterdir()):
        if path.name.startswith(".") or not (path.is_dir() or path.is_symlink()):
            continue
        record = dict(name=path.name, symlink=path.is_symlink())
        try:
            record.update(inspect_model(path.resolve(strict=True)))
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
            record["error"] = str(exc)
        records.append(record)
    versions = {}
    for name in ("numpy", "mlx", "mlx-lm", "mlx-vlm", "transformers"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(experiment="E003A", python=platform.python_version(),
                machine=platform.machine(), venv=sys.prefix != sys.base_prefix,
                packages=versions, models=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("CONTEXTBRIDGE_MODELS"))
    args = parser.parse_args()
    if not args.root or not Path(args.root).expanduser().is_dir():
        parser.error("Set CONTEXTBRIDGE_MODELS or pass --root pointing to a mounted model directory")
    print(json.dumps(inventory(Path(args.root).expanduser()), indent=2))
