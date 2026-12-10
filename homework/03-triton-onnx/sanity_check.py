"""Сравнение Triton и локального ONNX Runtime на одном JPEG."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort

from preprocessing import prepare_image

ROOT = Path(__file__).resolve().parent


def predict(url, encoded):
    request = Request(
        f"{url.rstrip('/')}/v2/models/ensemble/infer",
        data=json.dumps({
            "inputs": [{"name": "IMAGE_B64", "shape": [1, 1], "datatype": "BYTES", "data": [encoded]}],
            "outputs": [{"name": "EMBEDDING"}],
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        output, = json.load(response)["outputs"]
    if output["name"] != "EMBEDDING" or output["datatype"] != "FP32":
        raise ValueError(f"Unexpected Triton output: {output['name']} ({output['datatype']})")
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    encoded, = json.loads((ROOT / "inputs.json").read_text())["data"][0]["IMAGE_B64"]
    for _ in range(args.warmup):
        predict(args.url, encoded)
    actual = predict(args.url, encoded)
    session = ort.InferenceSession(
        ROOT / "model_repository/encoder/1/model.onnx", providers=["CPUExecutionProvider"]
    )
    reference, = session.run(["EMBEDDING"], {"PIXELS": prepare_image(encoded)[None]})
    if actual.shape != (1, 1024) or reference.shape != actual.shape:
        raise ValueError(f"Expected shape (1, 1024), got Triton {actual.shape}, ONNX {reference.shape}")
    np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4, equal_nan=False)
    print(f"Triton vs ONNX shape={actual.shape} max_abs_error={np.max(np.abs(actual - reference)):.3e}")


if __name__ == "__main__":
    main()
