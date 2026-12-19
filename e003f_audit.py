"""Offline inventory of local checkpoint code. No execution or model loading."""
import argparse
import hashlib
import json
from pathlib import Path
from e003f import MODELS, NAME


def inventory(folder):
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(folder / "config.json")
    files = {}
    for p in sorted(folder.rglob("*")):
        if not (p.suffix == ".py" or p.name.endswith("config.json")):
            continue
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 8 * 1024**2:
            raise ValueError(f"Review separately: {p}")
        raw = p.read_bytes()
        info = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        if p.suffix == ".json":
            data = json.loads(raw)
            info["loader_fields"] = {k: data[k] for k in
                ("auto_map", "model_file", "tokenizer_class", "processor_class", "model_type")
                if k in data}
        files[p.relative_to(folder).as_posix()] = info
    return {"experiment": "E003F-audit", "model": NAME, "files": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=MODELS)
    args = parser.parse_args()
    print(json.dumps(inventory(args.root / NAME), indent=2))
