"""Studio-only Qwen3 baseline. Synchronous greedy steps, including after EOS."""
import argparse
import gc
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from e003a import inspect_model

NAME = "Qwen3-0.6B-4bit"


def preflight(root):
    path = (Path(root).expanduser() / NAME).resolve(strict=True)
    info = inspect_model(path)
    if info["model_type"] != "qwen3" or info["weight_status"] != "files present":
        raise ValueError(f"Unexpected model or missing weights: {info}")
    if info["safetensors_bytes"] > 1024**3 or info["geometry"]["num_hidden_layers"] != 28:
        raise ValueError("E003B is restricted to the small 28-layer checkpoint")
    return path, info


def chunks(tokens):
    for start in range(0, len(tokens), 512):
        yield tokens[start:start + 512]


def snapshot(cache, expected):
    if len(cache) != 28 or any(int(c.offset) != expected for c in cache):
        raise ValueError(f"Expected 28 caches at offset {expected}")
    pairs = []
    capacity = 0
    for layer, c in enumerate(cache):
        key, value = c.state[:2]  # Later entries can include integer metadata.
        live = []
        for tensor in (key, value):
            if (not hasattr(tensor, "shape") or len(tensor.shape) != 4
                    or tensor.shape[2] < expected):
                raise ValueError(f"Invalid dense KV buffer at layer {layer}")
            capacity += int(tensor.nbytes)
            if tensor.shape[2] > expected:
                tensor = tensor[:, :, :expected, :]
            live.append(tensor)
        pairs.append(live)
    return dict(offset=expected, layers=len(cache), cache_type=type(cache[0]).__name__,
                dtype=str(pairs[0][0].dtype), key_shape=list(pairs[0][0].shape),
                value_shape=list(pairs[0][1].shape),
                buffer_capacity_bytes=capacity,
                logical_bytes=sum(int(x.nbytes) for pair in pairs for x in pair))


def trial(mx, model, make_cache, tokens, steps):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    cache = make_cache(model)
    start = perf_counter()
    for part in chunks(tokens):
        logits = model(mx.array([part]), cache=cache)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        del logits
    elapsed = perf_counter() - start
    initial = snapshot(cache, len(tokens))
    output = [int(nxt.item())]
    start = perf_counter()
    for _ in range(steps):
        nxt = mx.argmax(model(nxt[:, None], cache=cache)[:, -1, :], axis=-1)
        mx.eval(nxt)
        output.append(int(nxt.item()))
    decode = perf_counter() - start
    return dict(prompt_tokens=len(tokens), prefill_seconds=elapsed,
                prefill_tps=len(tokens)/elapsed, decode_steps=steps,
                decode_seconds=decode, decode_tps=steps/decode, token_ids=output,
                after_prefill=initial, after_decode=snapshot(cache, len(tokens)+steps),
                mlx_peak_bytes=mx.get_peak_memory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("CONTEXTBRIDGE_MODELS"))
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    if not args.root:
        parser.error("Set CONTEXTBRIDGE_MODELS or use --root")
    path, info = preflight(args.root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    start = perf_counter()
    model, tokenizer = load(str(path))
    mx.eval(model.parameters())
    report = dict(experiment="E003B", model=NAME, inventory=info,
                  load_seconds=perf_counter()-start, mlx_active_after_load=mx.get_active_memory(),
                  python=platform.python_version(), machine=platform.machine(),
                  packages={p: version(p) for p in ("mlx", "mlx-lm", "numpy", "transformers")},
                  runs=[])
    base = tokenizer.encode("def square(x):\n    return x * x\n\n", add_special_tokens=False)
    tokens = (base * (8192 // len(base) + 1))[:8192]
    trial(mx, model, make_prompt_cache, tokens[:128], 4)
    for n in (512, 2048, 8192):
        for i in range(args.repeats):
            row = trial(mx, model, make_prompt_cache, tokens[:n], 64)
            row["repeat"] = i+1
            report["runs"].append(row)
            print(f"{n} run {i+1}: {row['prefill_tps']:.1f} prefill, "
                  f"{row['decode_tps']:.1f} decode tok/s", file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
