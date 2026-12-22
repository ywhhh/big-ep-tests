#!/usr/bin/env python3
"""Build a benchmark-only overlay in a fresh directory, without touching the image."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "manifest.json").read_text())
SDIST = ("https://files.pythonhosted.org/packages/92/21/6e0b077dc4a0b28f5a8ce8bb352a38d"
         "7196650d681fd4faa87f8dc622eff/vllm-0.34.0.tar.gz")
SDIST_SHA = "fcad848b246a9d8652b47e6425af92334dc02492f9802720f54e27b823cf0113"
PR_FILES = "https://api.github.com/repos/vllm-project/vllm-ascend/pulls/21624/files?per_page=100"
MODELS = {
    "target": "https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp/resolve/master/",
    "draft": "https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview/resolve/"
             "187f8f6f792d931af93f96c8d2271a084e00280d/",
}


def check(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}: expected {expected}, got {h.hexdigest()}")


def get(local, url, dest, checksum=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if local:
        shutil.copyfile(local, dest)
    else:
        req = Request(url, headers={"User-Agent": "kimi-ep64-benchmark/1"})
        with urlopen(req, timeout=120) as src, dest.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if checksum:
        check(dest, checksum)


def apply(work, patch):
    # Never let git apply infer and modify an enclosing repository.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(work.parent))
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch.resolve())],
                   cwd=work, env=env, check=True)


def prepare(args, tmp):
    overlay = tmp / "src/ported"
    for path, sha in META["plugin_base"].items():
        check(args.plugin / path, sha)
    shutil.copytree(args.plugin / "vllm_ascend", overlay / "vllm_ascend",
                    symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if not list((overlay / "vllm_ascend").glob("vllm_ascend_C*.so")):
        raise ValueError("--plugin must point at the built Ascend plugin, including native operators")
    get(args.pr_files, PR_FILES, tmp / "files.json")
    patch = tmp / "localtp.patch"
    with patch.open("w", encoding="utf-8") as f:
        for change in json.loads((tmp / "files.json").read_text()):
            path = change["filename"]
            if path.startswith("vllm_ascend/"):
                if path not in META["plugin_base"] or change["status"] != "modified":
                    raise ValueError(f"unexpected PR change: {path}")
                f.write(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n")
                hunk = change["patch"]
                # The image already guards EC transfer with use_v2_model_runner.
                # Port exactly one *context* line without changing its behavior.
                if path == "vllm_ascend/worker/worker.py":
                    hunk = hunk.replace("         if has_ec_transfer():",
                                        '         if getattr(self, "use_v2_model_runner", False) and has_ec_transfer():')
                f.write(hunk + "\n")
    check(patch, META["pr_patch"])
    apply(overlay, patch)

    archive = tmp / "vllm-0.34.0.tar.gz"
    get(args.sdist, SDIST, archive, SDIST_SHA)
    with tarfile.open(archive) as src:
        for member in src:
            path = PurePosixPath(member.name)
            if (not member.isfile() or ".." in path.parts or path.is_absolute()
                    or len(path.parts) < 2 or path.parts[0] != "vllm-0.34.0"
                    or path.parts[1] not in ("vllm", "LICENSE", "NOTICE", "PKG-INFO")):
                continue
            dst = tmp / "runtime" / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.extractfile(member) as reader, dst.open("wb") as out:
                shutil.copyfileobj(reader, out)
    apply(tmp, HERE / "decode.patch")
    for path, sha in META["plugin_result"].items():
        check(overlay / path, sha)
    for kind, url in MODELS.items():
        local = getattr(args, kind)
        for name, digest in META[kind].items():
            get(local / name if local else None, url + name, tmp / "conf" / kind / name, digest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--plugin", type=Path, default=Path("/vllm-workspace/vllm-ascend"))
    p.add_argument("--sdist", type=Path, help="local vllm-0.34.0.tar.gz")
    p.add_argument("--pr-files", type=Path, help="local PR #21624 files JSON, per_page=100")
    p.add_argument("--target", type=Path, help="local target metadata directory")
    p.add_argument("--draft", type=Path, help="local draft metadata directory")
    args = p.parse_args()
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = ("src/ported", "runtime/vllm-0.34.0", "conf/target", "conf/draft")
    for rel in paths:
        if os.path.lexists(root / rel):
            raise FileExistsError(f"existing benchmark path {root / rel}; use a fresh --work directory")
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as scratch:
        tmp = Path(scratch)
        prepare(args, tmp)
        for rel in paths:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).rename(root / rel)
    print("READY: vLLM 0.34.0 + localTP8 overlay, target/draft metadata only")


if __name__ == "__main__":
    main()
