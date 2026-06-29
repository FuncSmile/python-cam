"""Quick GPU sanity check for onnxruntime-gpu on the RTX 2050.

Run via the launcher so the CUDA libs are found:
    ./run_gpu.sh check_gpu.py
"""

from __future__ import annotations

import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def main() -> None:
    print("onnxruntime:", ort.__version__)
    print("available providers:", ort.get_available_providers())

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        print("CUDAExecutionProvider NOT available -> running on CPU only.")
        return

    # Build a small matmul-heavy graph to actually exercise the GPU.
    n = 512
    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [n, n])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [n, n])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [n, n])
    graph = helper.make_graph([helper.make_node("MatMul", ["A", "B"], ["Y"])],
                              "matmul", [a, b], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    path = "/tmp/_gpu_check_matmul.onnx"
    onnx.save(model, path)

    sess = ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("session running on:", sess.get_providers()[0])

    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n), dtype=np.float32)
    B = rng.standard_normal((n, n), dtype=np.float32)

    for _ in range(5):  # warm up
        sess.run(None, {"A": A, "B": B})
    t = time.perf_counter()
    for _ in range(50):
        sess.run(None, {"A": A, "B": B})
    ms = (time.perf_counter() - t) / 50 * 1000
    print(f"{n}x{n} MatMul on GPU: {ms:.2f} ms/run  -> GPU is working.")


if __name__ == "__main__":
    main()
