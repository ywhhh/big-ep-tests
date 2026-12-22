"""Optional workaround for a container with mixed NumPy/SciPy wheel contents."""
import argparse
import base64
import hashlib
import importlib.metadata as metadata
from pathlib import Path
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    out = args.work / "runtime/vendor"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        for name, version in [("numpy", "1.26.4"), ("scipy", "1.13.1")]:
            dist = next((d for d in metadata.distributions()
                         if d.name == name and d.version == version), None)
            if not dist or not dist.files:
                raise RuntimeError(f"image lacks {name}=={version} or wheel RECORD")
            for f in dist.files:
                if f.is_absolute() or ".." in f.parts or "__pycache__" in f.parts:
                    continue
                data = f.locate().read_bytes()
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                if f.hash and (f.hash.mode != "sha256" or f.hash.value != digest):
                    raise ValueError(f"invalid wheel file {f}")
                dest = Path(stage) / f
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            print("Exported", name, version)
        Path(stage).rename(out)


if __name__ == "__main__":
    main()
