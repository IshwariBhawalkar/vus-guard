"""Checksums for frozen artifacts and pinned external sources."""
import hashlib
import json
import os
import subprocess

from .paths import PROVENANCE, ROOT


class ProvenanceError(RuntimeError):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(name: str) -> dict:
    with open(os.path.join(PROVENANCE, name)) as fh:
        return json.load(fh)


def verify_files(expected: dict, base: str = None) -> dict:
    """Return {relative_path: (ok, actual_sha256)} for every file in `expected`."""
    base = ROOT if base is None else base
    out = {}
    for rel_path, want in expected.items():
        p = os.path.join(base, rel_path)
        got = sha256_file(p) if os.path.exists(p) else None
        out[rel_path] = (got == want, got)
    return out


def verify_frozen_v1(paths=None) -> None:
    """Raise ProvenanceError if any frozen V1 artifact differs from the manifest."""
    files = load_json("frozen_v1_manifest.json")["files"]
    if paths is not None:
        files = {k: v for k, v in files.items() if k in paths}
    bad = {k: got for k, (ok, got) in verify_files(files).items() if not ok}
    if bad:
        raise ProvenanceError(
            "Frozen VUS-Guard V1 artifacts do not match provenance/frozen_v1_manifest.json: "
            + ", ".join(f"{k} (sha256={v})" for k, v in bad.items()))


def fetch_git_files(repo_url: str, commit: str, files: list, dest: str) -> None:
    """Fetch specific files of a public git repository at an exact commit (no history).

    Uses a blob-less fetch of a single commit, then checks out only the requested paths.
    """
    os.makedirs(dest, exist_ok=True)

    def git(*args):
        subprocess.run(["git", "-C", dest, *args], check=True)

    if not os.path.isdir(os.path.join(dest, ".git")):
        git("init", "-q")
        git("remote", "add", "origin", repo_url)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "-q", commit, "--", *files)


def check_hashes(expected: dict, base: str) -> None:
    bad = [k for k, (ok, _) in verify_files(expected, base).items() if not ok]
    if bad:
        raise ProvenanceError(f"checksum mismatch for {bad} under {base}")
