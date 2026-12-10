"""Экспорт MobileNetV3 Small и сравнение PyTorch с ONNX Runtime."""

from pathlib import Path

import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from thop import profile
from thop.vision.basic_hooks import zero_ops

from check_export import check_export

MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "94035ab3b043cabc275ae2beb237950616a55587"
ONNX_PATH = Path(__file__).resolve().parent / "model_repository/encoder/1/model.onnx"


def load_encoder():
    weights = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)
    model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False)
    model.load_state_dict(load_file(weights))
    model.reset_classifier(0)
    return model.eval()


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = load_encoder()
    pixels = torch.rand(4, 3, 224, 224)
    torch.onnx.export(
        model,
        (pixels[:2],),
        ONNX_PATH,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(ONNX_PATH, options, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        for size in (1, 4):
            batch = pixels[:size]
            reference = model(batch).numpy()
            error = check_export(session, {"PIXELS": batch.numpy()}, reference)
            print(f"B={size} shape={reference.shape} max_abs_error={error:.3e}")

    # Считаем MAC свёрток. THOP по умолчанию добавляет операции нормализации и пулинга.
    macs, _ = profile(
        model,
        inputs=(pixels[:1],),
        custom_ops={torch.nn.BatchNorm2d: zero_ops, torch.nn.AdaptiveAvgPool2d: zero_ops},
        verbose=False,
    )
    print(f"B=1 convolution MAC={int(macs):,} FLOP={int(2 * macs):,}")


if __name__ == "__main__":
    main()
