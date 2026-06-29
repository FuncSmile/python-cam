#!/usr/bin/env bash
# Launch any python script in the venv with the pip-installed CUDA 13 / cuDNN
# libraries on LD_LIBRARY_PATH, so onnxruntime-gpu can use the RTX 2050.
#
# Usage:  ./run_gpu.sh check_gpu.py
#         ./run_gpu.sh pinch_effect_lens.py     (once detection is ported to ONNX)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NV="$HERE/creative_cam/lib/python3.12/site-packages/nvidia"
LIBS="$(find "$NV" -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | tr '\n' ':')"
export LD_LIBRARY_PATH="${LIBS}${LD_LIBRARY_PATH:-}"
exec "$HERE/creative_cam/bin/python" "$@"
