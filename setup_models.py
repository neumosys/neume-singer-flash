"""Download the Flash inference files or verify a local installation offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
MANIFEST = json.loads((ROOT / "model_files.json").read_text())


def _valid(path, size, digest, verify):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if not verify:
        return True
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest() == digest


def missing(model_dir=DEFAULT_DIR, *, verify=False):
    root = Path(model_dir)
    return [name for source in MANIFEST.values() for name, (size, digest) in source["files"].items()
            if not _valid(root / name, size, digest, verify)]


def ensure(model_dir=DEFAULT_DIR, say=print, *, verify=False):
    """Skip hashing existing files on server startup. Always verify new downloads."""
    root = Path(model_dir)
    need = missing(root, verify=verify)
    if need:
        from huggingface_hub import hf_hub_download
        for repo, source in MANIFEST.items():
            for name, (size, digest) in source["files"].items():
                if name not in need:
                    continue
                path = root / name
                if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                    raise RuntimeError(f"Check the linked model file before replacing it: {path}")
                say(f"Downloading {name} from huggingface.co/{repo}")
                hf_hub_download(repo, name, revision=source["revision"], local_dir=root,
                                force_download=path.exists())
                if not _valid(path, size, digest, True):
                    raise RuntimeError(f"Checksum mismatch for {name}. Run python setup_models.py to retry.")
    (root / "voices").mkdir(parents=True, exist_ok=True)
    return need


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify local files without downloading")
    if parser.parse_args().check:
        invalid = missing(verify=True)
        if invalid:
            raise SystemExit("Missing or invalid files: " + ", ".join(invalid))
        print("All Flash files verified.")
    else:
        ensure(verify=True)
        print("Flash is ready.")
