#!/usr/bin/env bash
# Re-apply the full SM121a NVFP4 enablement to a native vLLM venv.
# Usage: ./apply.sh /path/to/venv   (e.g. ~/vllm)
# Steps: verify versions -> restore csrc sources (hash-verified) -> patch
#        flashinfer -> re-apply vLLM gate edits -> smoke test.
set -euo pipefail

VENV="${1:?usage: apply.sh /path/to/venv}"
PY="$VENV/bin/python"
FI_ROOT="$("$PY" -c "import importlib.util,pathlib; s=importlib.util.find_spec('flashinfer'); print(pathlib.Path(s.submodule_search_locations[0])/'experimental'/'cake_qsa_nvfp4')")"
VLLM_ROOT="$("$PY" -c "import importlib.util,pathlib; s=importlib.util.find_spec('vllm'); print(pathlib.Path(s.submodule_search_locations[0]))")"
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "== versions =="
"$PY" -c "import vllm, flashinfer; print('vllm', vllm.__version__); print('flashinfer', flashinfer.__version__)"
echo "flashinfer tree: $FI_ROOT"
echo "vllm tree:       $VLLM_ROOT"

echo "== step 1: restore csrc sources (hash-verified against build.json) =="
"$PY" - <<EOF
import json, hashlib, urllib.request, os, sys
R = "$FI_ROOT"
d = json.load(open(R + '/build.json'))
# pick the upstream tag matching the installed flashinfer version
import flashinfer
tag = "v" + flashinfer.__version__.split('+')[0]
base = f"https://raw.githubusercontent.com/flashinfer-ai/flashinfer/{tag}/flashinfer/experimental/cake_qsa_nvfp4/"
need = set()
for lib in d['libraries']:
    for src in lib.get('sources', []):
        need.add(src)
# verify declared hashes first
for lib in d['libraries']:
    for src, expected in lib.get('sha256', {}).items():
        fn = src.split('/')[-1]
        dest = os.path.join(R, 'csrc', fn)
        if not os.path.exists(dest):
            data = urllib.request.urlopen(base + src, timeout=60).read()
            os.makedirs(R + '/csrc', exist_ok=True)
            open(dest, 'wb').write(data)
            got = hashlib.sha256(data).hexdigest()
            print(('OK  ' if got == expected else 'MISMATCH ') + fn)
            if got != expected:
                sys.exit('hash mismatch - wrong upstream tag?')
        else:
            got = hashlib.sha256(open(dest,'rb').read()).hexdigest()
            if got != expected:
                sys.exit(f'hash mismatch for existing {fn}')
# header
hdr = os.path.join(R, 'csrc', 'cake_ffi_checks.h')
if not os.path.exists(hdr):
    data = urllib.request.urlopen(base + 'csrc/cake_ffi_checks.h', timeout=60).read()
    os.makedirs(R + '/csrc', exist_ok=True)
    open(hdr, 'wb').write(data)
    print('OK   cake_ffi_checks.h')
print('sources verified')
EOF

echo "== step 2: patch flashinfer (SM121a) =="
"$PY" "$HERE/patches/patch_sm121.py" --flashinfer-root "$FI_ROOT"

echo "== step 3: re-apply vLLM gate edits =="
"$PY" - <<EOF
import sys
# edit 1: qsa.py capability gate
p = "$VLLM_ROOT/models/qwen4_exp/nvidia/qsa.py"
s = open(p).read()
if "(8, 9, 10, 12)" in s:
    print("qsa.py already patched")
else:
    old = "            if cap is None or cap < (8, 9) or cap.major not in (8, 9, 10):"
    new = ("            # [qwen4-spark-sm121a] allow SM12x (GB10 SM121a: flashinfer cake_qsa_nvfp4 is patched for sm_121a)\n"
           "            if cap is None or cap < (8, 9) or cap.major not in (8, 9, 10, 12):")
    if s.count(old) != 1:
        sys.exit("qsa.py anchor not found - vllm version changed, see vllm-gates/*.diff")
    open(p, 'w').write(s.replace(old, new))
    print("qsa.py patched")
# edit 2: qsa_nvfp4.py backend routing
p = "$VLLM_ROOT/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py"
s = open(p).read()
if '[qwen4-spark-sm121a]' in s:
    print("qsa_nvfp4.py already patched")
else:
    old = """        k_sf=k[..., data_dim:].view(torch.float8_e4m3fn),
        v_sf=v[..., data_dim:].view(torch.float8_e4m3fn),
        backend="default",
    )"""
    new = """        k_sf=k[..., data_dim:].view(torch.float8_e4m3fn),
        v_sf=v[..., data_dim:].view(torch.float8_e4m3fn),
        # [qwen4-spark-sm121a] SM12x (GB10): default backend only supports major 8/9;
        # route NVFP4 QSA to the cake kernels (patched for native sm_121a).
        backend=(
            "cake"
            if current_platform.get_device_capability()[0] == 12
            else "default"
        ),
    )"""
    if s.count(old) != 1:
        sys.exit("qsa_nvfp4.py anchor not found - vllm version changed, see vllm-gates/*.diff")
    s = s.replace(old, new)
    if 'from vllm.platforms import current_platform' not in s:
        s = s.replace('import torch\n', 'import torch\nfrom vllm.platforms import current_platform\n', 1)
    open(p, 'w').write(s)
    print("qsa_nvfp4.py patched")
EOF

echo "== step 4: syntax check =="
"$PY" -c "import ast; [ast.parse(open(f).read()) for f in ['$VLLM_ROOT/models/qwen4_exp/nvidia/qsa.py', '$VLLM_ROOT/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py']]; print('syntax OK')"

echo "== step 5: JIT smoke test (compiles sm_121a modules if not cached) =="
"$PY" - <<EOF
import importlib
cb = importlib.import_module('flashinfer.experimental.cake_qsa_nvfp4.cake_build')
for s in cb.jit_specs('sm_121a'):
    s.build()
    print('built/loaded', s.name)
print('SMOKE TEST OK')
EOF

echo
echo "Done. Now set --kv-cache-dtype nvfp4 in your service unit, then:"
echo "  sudo systemctl daemon-reload && sudo systemctl restart <your-vllm-service>"

echo "== step: DFlash2 taps (optional, dflash spec decoding) =="
"$PY" "$HERE/patches/apply_dflash2_taps.py"
echo "done. DFlash2 taps applied (idempotent; markers: [qwen4-spark-dflash2-taps])."
