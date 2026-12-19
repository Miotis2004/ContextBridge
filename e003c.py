"""Offline Qwen4 compatibility probe. No model construction or weight loading."""
import argparse
from collections import Counter
from importlib import metadata
import json
import os
from pathlib import Path
import struct

NAME = "Qwen4-35B-A3B-oQ4e-mtp"
MAX_HEADER = 100_000_000


def read_header(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated length")
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= min(MAX_HEADER, size - 8):
            raise ValueError("invalid header size")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError("expected a tensor map")
    header.pop("__metadata__", None)
    if not header:
        raise ValueError("empty shard")
    payload = size - 8 - length
    cursor = 0
    for item in sorted(header.values(), key=lambda t: t["data_offsets"]):
        start, end = item["data_offsets"]
        if (type(start) is not int or type(end) is not int
                or start != cursor or not start <= end <= payload):
            raise ValueError("invalid or non-contiguous tensor offsets")
        cursor = end
    if cursor != payload:
        raise ValueError("unaccounted payload bytes")
    return header, size


def component(name):
    parts = name.lower().split(".")
    for label, markers in (
        ("mtp", ("mtp", "multi_token_predictor")),
        ("vision", ("visual", "vision_tower", "vision_model")),
        ("embeddings", ("embed_tokens", "ngram", "ple", "engram")),
        ("experts", ("experts", "switch_mlp")),
        ("attention", ("self_attn", "linear_attn")),
    ):
        if any(p == m or p.startswith(m + "_") for p in parts for m in markers):
            return label
    return "other"


def inspect_shards(path):
    sizes, dtypes, seen = Counter(), Counter(), {}
    files, errors = {}, []
    for shard in sorted(path.glob("*.safetensors")):
        try:
            header, size = read_header(shard)
            files[shard.name] = size
            for name, item in header.items():
                if name in seen:
                    errors.append(f"duplicate tensor {name}")
                seen[name] = shard.name
                start, end = item["data_offsets"]
                sizes[component(name)] += end - start
                dtypes[item["dtype"]] += end - start
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            errors.append(f"{shard.name}: {exc}")
    if not files:
        errors.append("no readable safetensors")
    indexes = sorted(path.glob("*.safetensors.index.json"))
    for index in indexes:
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for key, filename in mapping.items():
            if seen.get(key) != filename:
                errors.append(f"{index.name}: {key} missing or outside {filename}")
    return dict(files=files, file_bytes=sum(files.values()), tensors=len(seen),
                indexes_checked=len(indexes), payload_bytes_by_dtype=dtypes,
                estimated_component_bytes=sizes, errors=errors)


def probe(config):
    try:
        from mlx_lm.utils import _get_classes
    except (ImportError, OSError) as exc:
        return dict(status="probe_unavailable", reason=str(exc))
    try:
        model, args = _get_classes(config=config)
    except (ImportError, ValueError, KeyError, AttributeError, TypeError, OSError) as exc:
        return dict(status="unresolved", reason=f"{type(exc).__name__}: {exc}")
    return dict(status="resolved", module=model.__module__, model=model.__name__,
                args=args.__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("CONTEXTBRIDGE_MODELS"))
    args = parser.parse_args()
    if not args.root:
        parser.error("Pass --root or set CONTEXTBRIDGE_MODELS")
    path = Path(args.root).expanduser() / NAME
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != "qwen4_moe":
            parser.error("Expected qwen4_moe")
        shards = inspect_shards(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    os.environ["HF_HUB_OFFLINE"] = "1"
    packages = {}
    for pkg in ("mlx", "mlx-lm", "mlx-vlm"):
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = None
    report = dict(experiment="E003C", model=NAME, packages=packages,
                  weights_loaded=False, shards=shards,
                  qwen3_control=probe({"model_type": "qwen3"}),
                  qwen4_loader=probe(cfg))
    print(json.dumps(report, indent=2))
    return 1 if shards["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
