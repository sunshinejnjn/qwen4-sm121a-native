#!/usr/bin/env bash
# Check SM121a NVFP4 support in a native vLLM venv. Site-packages is never
# modified; the only mutation is (re)installing the qwen4-sm75-dflashvocatrimj-plugin from
# this repo's ./plugin directory when it is missing (check 3). All former
# patches are now covered:
#   - qsa.py capability gate: upstream allows SM12x natively (cap.major > 12).
#   - NVFP4 QSA attention: upstream routes SM12x (capability >= 110) to the
#     native triton path, so the flashinfer cake backend is not needed.
#   - DFlash2 hidden-state taps: provided at runtime by the qwen4-sm75-dflashvocatrimj-plugin
#     vLLM plugin (vendored in ./plugin of this repo).
# If a future vllm update changes any of these, the script fails closed with a
# clear message instead of patching blindly.
# Usage: ./apply.sh /path/to/venv   (e.g. ~/vllm)
set -euo pipefail

VENV="${1:?usage: apply.sh /path/to/venv}"
PY="$VENV/bin/python"

echo "== versions =="
"$PY" -c "import vllm, flashinfer; print('vllm', vllm.__version__); print('flashinfer', flashinfer.__version__)"

echo "== check 1: qsa.py capability gate allows SM12x =="
"$PY" - <<EOF
import sys, pathlib, importlib.util
s = importlib.util.find_spec('vllm')
p = pathlib.Path(next(iter(s.submodule_search_locations))) / 'models' / 'qwen4_exp' / 'nvidia' / 'qsa.py'
src = p.read_text()
if 'cap.major > 12' in src:
    print('OK: qsa.py natively allows SM12x (cap.major > 12)')
elif '(8, 9, 10, 12)' in src:
    print('OK: qsa.py has the SM12x gate patch applied')
else:
    sys.exit('FAIL: qsa.py gate unrecognized - vllm version changed, '
             'check models/qwen4_exp/nvidia/qsa.py manually')
EOF

echo "== check 2: NVFP4 QSA routes to the native triton path on SM12x =="
"$PY" - <<EOF
import sys, pathlib, importlib.util
s = importlib.util.find_spec('vllm')
root = pathlib.Path(next(iter(s.submodule_search_locations)))
qsa = (root / 'models' / 'qwen4_exp' / 'nvidia' / 'qsa.py').read_text()
if 'qsa_nvfp4_triton' in qsa and 'has_device_capability(110)' in qsa:
    print('OK: NVFP4 QSA uses the native triton path for capability >= 110')
else:
    sys.exit('FAIL: NVFP4 QSA routing unrecognized - vllm version changed, '
             'check models/qwen4_exp/nvidia/qsa.py manually')
from vllm.platforms import current_platform
current_platform.init()
import torch
cap = torch.cuda.get_device_capability()
if not current_platform.has_device_capability(110):
    sys.exit(f'FAIL: device capability {cap} would not take the triton path')
print(f'OK: device capability {cap} takes the triton path')
EOF

echo "== check 3: qwen4-sm75-dflashvocatrimj-plugin installed (auto-install from ./plugin if missing) =="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$SCRIPT_DIR/plugin"
if "$PY" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('qwen4_sm75_dflashvocatrimj') else 1)" 2>/dev/null; then
    echo "OK: qwen4_sm75_dflashvocatrimj plugin already installed"
else
    if [ ! -d "$PLUGIN_DIR" ]; then
        echo "FAIL: qwen4_sm75_dflashvocatrimj plugin not installed and $PLUGIN_DIR not found" >&2
        echo "      (run this script from the repo checkout, or install manually:" >&2
        echo "        pip install -e <repo>/plugin)" >&2
        exit 1
    fi
    echo "plugin missing - installing from $PLUGIN_DIR ..."
    "$PY" -m pip install -e "$PLUGIN_DIR"
    # Verify the import actually works (editable installs can silently fail
    # when the package layout does not match the pyproject packages pattern).
    if ! "$PY" -c "import qwen4_sm75_dflashvocatrimj" 2>/dev/null; then
        echo "FAIL: pip reported success but 'import qwen4_sm75_dflashvocatrimj' fails -" >&2
        echo "      check the plugin package layout in $PLUGIN_DIR" >&2
        exit 1
    fi
    echo "OK: qwen4_sm75_dflashvocatrimj plugin installed from $PLUGIN_DIR and import verified"
fi

echo
echo "All checks passed - no site-packages patching needed."
echo "Service config reminder: dflash requires --speculative-config with"
echo "method=dflash and the draft checkpoint; KV cache uses --kv-cache-dtype nvfp4."
