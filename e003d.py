"""E003D: offline tensor inventory and optional class imports, no model load."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from importlib import import_module, metadata
import json
import math
import os
from pathlib import Path
import struct
import sys

from e003c import NAME, component, inspect_shards, read_header

WIDTH = {"U32": 4, "BF16": 2, "F16": 2, "F32": 4, "I64": 8}
FLOATS = {"BF16", "F16", "F32"}


def classify(base):
    parts = base.lower().replace("n_gram", "ngram").split(".")
    if any(p in ("visual", "vision_model", "vision_tower", "mtp") for p in parts):
        return "auxiliary"
    if any("ngram" in p or "engram" in p for p in parts):
        return "ngram"
    if any(p == "ple" or p.startswith("ple_") or "per_layer" in p for p in parts):
        return "per_layer"
    if parts[-1] in ("embed_tokens", "word_embeddings", "tok_embeddings"):
        return "token"
    return "other"


def row_plan(base, tensors, quant):
    """Validate dense or affine row geometry independently of model semantics."""
    weight = tensors[base + ".weight"]
    shape = weight["shape"]
    if len(shape) != 2 or not all(shape):
        return {"reason": "requires a nonempty matrix"}
    rows, columns = shape
    names = [base + ".weight"]
    result = {}
    if weight["dtype"] == "U32":
        spec = {k: quant.get(k) for k in ("bits", "group_size", "mode")}
        override = quant.get(base, quant.get(base + ".weight", {}))
        if not isinstance(override, dict):
            return {"reason": "unexpected quantization override"}
        spec.update(override)
        bits, group = spec["bits"], spec["group_size"]
        result["quantization"] = spec
        if (spec["mode"] != "affine" or type(bits) is not int or bits <= 0
                or type(group) is not int or group <= 0 or columns*32 % (bits*group)):
            return dict(result, reason="unverified packed geometry or mode")
        columns = columns*32 // bits
        for suffix in (".scales", ".biases"):
            name = base + suffix
            t = tensors.get(name)
            if not t or t["shape"] != [rows, columns // group] or t["dtype"] not in FLOATS:
                return dict(result, reason="missing or incompatible " + suffix)
            names.append(name)
    elif weight["dtype"] not in FLOATS:
        return {"reason": "unsupported storage dtype"}
    strides = {n: tensors[n]["bytes"] // rows for n in names}
    result.update(rows=rows, logical_columns=columns, strides=strides,
                  bytes_per_row=sum(strides.values()), table_bytes=rows*sum(strides.values()))
    return result


def inventory(path):
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "qwen4_moe":
        raise ValueError("expected qwen4_moe")
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    summary = inspect_shards(path)
    if summary["errors"]:
        raise ValueError(str(summary["errors"][:3]))
    tensors, totals = {}, Counter()
    for filename in summary["files"]:
        shard = path / filename
        header, _ = read_header(shard)
        with shard.open("rb") as stream:
            start = 8 + struct.unpack("<Q", stream.read(8))[0]
        for name, item in header.items():
            shape, dtype = item["shape"], item["dtype"]
            lo, hi = item["data_offsets"]
            if (dtype not in WIDTH or any(type(d) is not int or d < 0 for d in shape)
                    or math.prod(shape)*WIDTH[dtype] != hi-lo):
                raise ValueError(f"unsupported dtype or inconsistent shape for {name}")
            category = classify(name.rpartition(".")[0])
            totals[category] += hi-lo
            tensors[name] = dict(shard=filename, offset=start+lo, bytes=hi-lo,
                                 shape=shape, dtype=dtype, category=category,
                                 e003c_component=component(name))
    groups = {}
    for name, entry in tensors.items():
        if not name.endswith(".weight") or entry["category"] == "other":
            continue
        base = name[:-7]
        leaf = base.lower().split(".")[-1]
        if any(p in leaf for p in ("proj", "norm", "gate", "linear")):
            continue
        if entry["category"] == "auxiliary" or not (
                "embed" in leaf or leaf in ("table", "ngram", "engram", "ple")
                or leaf.endswith("_table") or (leaf.isdecimal() and
                any("embed" in p for p in base.lower().split(".")[:-1]))):
            continue
        groups[base] = row_plan(base, tensors, quant)
    return dict(shards=summary, bytes_by_name_family=totals, row_plans=groups,
                row_candidate_bytes=sum(g.get("table_bytes", 0) for g in groups.values()),
                tensors=tensors)


def loaders(do_import):
    results = {}
    for package in ("mlx-lm", "mlx-vlm"):
        try:
            dist = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            results[package] = dict(status="not_installed")
            continue
        prefix = package.replace("-", "_") + ".models.qwen4_moe"
        candidates = [prefix]
        if package == "mlx-vlm":
            candidates.append(prefix + ".qwen4_moe")
        result = dict(version=dist.version, status="not_probed",
                      module_files=[str(f) for f in dist.files or []
                                    if str(f).startswith(prefix.replace(".", "/"))])
        results[package] = result
        if do_import:
            result.update(status="unresolved", attempts={})
            for module in candidates:
                try:
                    cls = getattr(import_module(module), "Model")
                    if not isinstance(cls, type):
                        raise TypeError("Model is not a class")
                except Exception as exc:  # preserve diagnostics for optional backends
                    result["attempts"][module] = f"{type(exc).__name__}: {exc}"
                else:
                    result.update(status="class_found", module=module)
                    break
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("CONTEXTBRIDGE_MODELS"))
    parser.add_argument("--probe-loaders", action="store_true")
    args = parser.parse_args()
    if not args.root:
        parser.error("set CONTEXTBRIDGE_MODELS or pass --root")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        report = inventory(Path(args.root).expanduser() / NAME)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as exc:
        parser.error(str(exc))
    with redirect_stdout(sys.stderr):
        backends = loaders(args.probe_loaders)
    report.update(experiment="E003D", model=NAME, weights_loaded=False, loaders=backends)
    print(f"{report['shards']['tensors']} tensors, "
          f"{report['row_candidate_bytes']/2**30:.3f} GiB in candidate tables",
          file=sys.stderr)
    ranked = sorted(report["row_plans"].items(),
                    key=lambda pair: pair[1].get("table_bytes", 0), reverse=True)
    for name, plan in ranked[:10]:
        print(name, plan.get("reason") or
              f"{plan['rows']} rows x {plan['bytes_per_row']} bytes", file=sys.stderr)
    for package, result in backends.items():
        print(package, result["status"], file=sys.stderr)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
