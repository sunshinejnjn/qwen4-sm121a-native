#!/usr/bin/env python3
"""SM121a native support patch for FlashInfer CAKE QSA NVFP4 kernels.

EXPERIMENTAL COMPATIBILITY PATCH - not an NVIDIA or FlashInfer certification,
and not a demonstration of numerical equivalence with BF16 KV cache.

Context
-------
The FlashInfer 0.7.6 build used by this recipe does not register compute
capability (12, 1) (SM121a, NVIDIA GB10 / DGX Spark) among the architectures
supported by the experimental ``cake_qsa_nvfp4`` JIT module, even though the
CUDA compiler shipped in the container supports ``sm_121a`` natively.

This script performs BOTH historical phases in one idempotent run:

Phase 1 (``cake_jit.py``)
    * register ``(12, 1) -> sm_121a`` in ``ARCH_BY_CAPABILITY``;
    * extend architecture lists, kernel configuration tables
      (DECODE_THREADS, DECODE_CTAS_PER_SM, DECODE_FUSED_CTAS_PER_SM),
      long_stream strategy selection and module support lists.

Phase 2 (``build.json``)
    * register four native ``sm_121a`` library entries (decode,
      decode_whole_tile, decode_coop, merge) compiled with
      ``-gencode=arch=compute_121a,code=sm_121a`` (native, never SM120a in
      disguise), each with ``min_cuda=12.9``, verified source SHA-256s and a
      distinct JIT cache identity (``closure_sha256``).

Safety properties
-----------------
* Anchor checks before every substitution (exact-count match or abort).
* Source SHA-256 verification for every CUDA source referenced by the manifest.
* Idempotent: re-running on an already patched tree verifies the previous
  patch instead of applying it twice.
* Syntactic validation (compile()) of every rewritten Python file and JSON
  validation of the manifest afterwards.
* Explicit errors on any incompatibility; never bypasses an integrity check.

Note on closure_sha256
-----------------------
The experimental patch recomputes closure_sha256 as
sha256(json.dumps(entry, sort_keys=True)). The upstream manifest may use a
different closure algorithm; this script follows the experimental recipe
(verified working on the target host) and keeps every other upstream field.

Usage
-----
    python3 patch_sm121.py [--flashinfer-root PATH] [--check-only]

Run inside the built image (or against a matching FlashInfer tree).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_ROOT = Path(
    "/usr/local/lib/python3.14/dist-packages/flashinfer/experimental/cake_qsa_nvfp4"
)
MARKER = "# [qwen4-spark-sm121a]"

# Anchors in the ORIGINAL cake_jit.py with their expected occurrence counts.
# The original patch_sm121.py used str.replace(), which replaces ALL
# occurrences. These counts were measured on the pinned base image
# (flashinfer 0.7.6 tree in vllm/vllm-openai:qwen4@sha256:63a160da...)
# and encode the expected upstream structure. Any deviation fails closed.
JIT_ANCHORS = [
    # ARCHES tuple: one occurrence.
    ('"sm_120a")', '"sm_120a", "sm_121a")', 1),
    # MODULES arches lists: decode, decode_whole_tile, decode_coop, merge.
    ('"sm_120a"]', '"sm_120a", "sm_121a"]', 4),
    # DECODE_THREADS table.
    ('"sm_120a": 128,', '"sm_120a": 128,\n    "sm_121a": 128,', 1),
    # DECODE_CTAS_PER_SM and DECODE_FUSED_CTAS_PER_SM tables.
    ('"sm_120a": 2,', '"sm_120a": 2,\n    "sm_121a": 2,', 2),
    # long_stream strategy selection.
    ('"sm_120a": "long_stream"', '"sm_120a": "long_stream", "sm_121a": "long_stream"', 1),
]

EXPECTED_LIBRARIES = 4
EXPECTED_MIN_CUDA = "12.9"


def fail(msg: str) -> None:
    print(f"patch_sm121.py: ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_n(text: str, old: str, new: str, expected: int, label: str) -> str:
    """Replace every occurrence of old, failing closed if the count differs."""
    count = text.count(old)
    if count != expected:
        fail(
            f"anchor check failed for {label}: "
            f"expected {expected} matches, found {count}"
        )
    return text.replace(old, new)


def replace_once(text: str, old: str, new: str, label: str) -> str:
    return replace_n(text, old, new, 1, label)


def patch_cake_jit(root: Path) -> bool:
    """Phase 1. Returns True if changes were applied."""
    path = root / "cake_jit.py"
    if not path.is_file():
        fail(f"cake_jit.py not found under {root} - wrong FlashInfer tree?")
    text = path.read_text()
    if MARKER in text:
        if '"sm_121a": 128,' not in text or "(12, 1)" not in text:
            fail("marker present but patch content incomplete - refusing to continue")
        print("patch_sm121.py: cake_jit.py already patched (idempotent no-op)")
        return False
    # Phase 1a: capability map entry (historically added by the first patch).
    if "(12, 1)" not in text:
        cap_anchor = "(12, 0):"
        if text.count(cap_anchor) != 1:
            fail(f"capability map anchor {cap_anchor!r} not found exactly once")
        # Anchor on the FULL line so the marker never lands mid-entry.
        cap_line = cap_anchor + ' "sm_120a",'
        if text.count(cap_line) != 1:
            fail(f"capability map line {cap_line!r} not found exactly once")
        text = replace_once(
            text,
            cap_line,
            '(12, 1): "sm_121a", ' + cap_line + f"  {MARKER}",
            "cake_jit.py capability map",
        )
    # Phase 1b: arch lists, kernel tables, strategy selection.
    for old, new, expected in JIT_ANCHORS:
        if old in text:
            text = replace_n(text, old, new, expected, f"cake_jit.py {old[:40]}")
        elif new not in text:
            fail(f"anchor {old!r} missing from cake_jit.py - upstream version mismatch")
    compile(text, str(path), "exec")
    path.write_text(text)
    print("patch_sm121.py: cake_jit.py patched (arch map, tables, strategy lists)")
    return True


def patch_build_json(root: Path) -> bool:
    """Phase 2. Returns True if changes were applied."""
    path = root / "build.json"
    if not path.is_file():
        fail(f"build.json not found under {root} - wrong FlashInfer tree?")
    data = json.loads(path.read_text())
    libs = data.get("libraries", [])
    existing = [l for l in libs if l.get("arch") == "sm_121a"]
    if existing:
        if len(existing) != EXPECTED_LIBRARIES:
            fail(f"expected {EXPECTED_LIBRARIES} sm_121a entries, found {len(existing)}")
        for entry in existing:
            if entry.get("min_cuda") != EXPECTED_MIN_CUDA:
                fail(f"sm_121a entry {entry['name']} has wrong min_cuda")
            if "compute_121a" not in json.dumps(entry):
                fail(f"sm_121a entry {entry['name']} is not native gencode")
        print("patch_sm121.py: build.json already patched (idempotent no-op)")
        return False

    arch_flags = data.get("arch_flags", {})
    if "sm_120a" not in arch_flags:
        fail("sm_120a missing from arch_flags - upstream version mismatch")

    def convert(value):
        if isinstance(value, str):
            return value.replace("120a", "121a")
        if isinstance(value, list):
            return [convert(x) for x in value]
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        return value

    def enforce_native(value):
        if isinstance(value, str):
            return (value.replace("compute_120a", "compute_121a")
                     .replace("sm_120a", "sm_121a"))
        if isinstance(value, list):
            return [enforce_native(x) for x in value]
        if isinstance(value, dict):
            return {k: enforce_native(v) for k, v in value.items()}
        return value

    sm121_flags = enforce_native(convert(arch_flags["sm_120a"]))
    data["arch_flags"]["sm_121a"] = sm121_flags

    new_entries = []
    for old in libs:
        if old.get("arch") != "sm_120a":
            continue
        entry = enforce_native(convert(copy.deepcopy(old)))
        entry["min_cuda"] = EXPECTED_MIN_CUDA
        for source in entry.get("sources", []):
            src_path = root / source
            if not src_path.is_file():
                fail(f"source {source} missing for library {entry['name']}")
            actual = sha256_bytes(src_path.read_bytes())
            declared = entry.get("sha256", {}).get(source)
            if declared is None:
                fail(f"no declared sha256 for source {source}")
            if actual != declared:
                fail(f"source hash mismatch for {source}: expected {declared}, got {actual}")
        entry.pop("closure_sha256", None)
        entry["closure_sha256"] = sha256_bytes(
            json.dumps(entry, sort_keys=True).encode()
        )
        new_entries.append(entry)
        print(f"patch_sm121.py: registered {entry['name']}")

    if len(new_entries) != EXPECTED_LIBRARIES:
        fail(
            f"expected {EXPECTED_LIBRARIES} sm_120a libraries to clone, "
            f"found {len(new_entries)} - upstream version mismatch"
        )
    data["libraries"].extend(new_entries)
    path.write_text(json.dumps(data, indent=2))
    json.loads(path.read_text())  # validate written manifest
    print("patch_sm121.py: build.json patched (4 native sm_121a libraries)")
    return True


def verify(root: Path) -> None:
    """Post-patch verification of both phases."""
    jit = (root / "cake_jit.py").read_text()
    checks = {
        "capability map (12, 1)": "(12, 1)" in jit,
        "sm_121a decode threads": '"sm_121a": 128,' in jit,
        "sm_121a ctas": '"sm_121a": 2,' in jit,
        "long_stream strategy": '"sm_121a": "long_stream"' in jit,
    }
    data = json.loads((root / "build.json").read_text())
    libs = [l for l in data["libraries"] if l.get("arch") == "sm_121a"]
    checks["4 sm_121a libraries"] = len(libs) == EXPECTED_LIBRARIES
    checks["native gencode"] = all(
        "compute_121a" in json.dumps(l) for l in libs
    )
    checks["min_cuda 12.9"] = all(
        l.get("min_cuda") == EXPECTED_MIN_CUDA for l in libs
    )
    checks["distinct closure ids"] = (
        len({l.get("closure_sha256") for l in libs}) == EXPECTED_LIBRARIES
    )
    ok = True
    for name, passed in checks.items():
        print(f"patch_sm121.py: verify {name}: {'OK' if passed else 'FAILED'}")
        ok = ok and passed
    if not ok:
        fail("post-patch verification failed")


def main() -> None:
    ap = argparse.ArgumentParser(description="SM121a NVFP4 CAKE patch (experimental)")
    ap.add_argument("--flashinfer-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="verify an already-patched tree; do not modify anything",
    )
    args = ap.parse_args()
    root = args.flashinfer_root
    if args.check_only:
        verify(root)
        print("patch_sm121.py: check-only verification passed")
        return
    changed = patch_cake_jit(root)
    changed = patch_build_json(root) or changed
    verify(root)
    print(
        "patch_sm121.py: DONE - "
        + ("patch applied" if changed else "tree already patched (idempotent)")
    )


if __name__ == "__main__":
    main()
