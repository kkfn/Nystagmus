import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import sys
import io
from unet1d import UNet1D

device = torch.device("cpu")
model = UNet1D(in_channels=1, out_channels=1, base_filters=64)
model.load_state_dict(torch.load("unet1d_output/best_model.pth", map_location=device))
model.eval()

dummy_input = torch.randn(1, 1, 512)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

torch.onnx.export(
    model,
    dummy_input,
    "cpp_demo/model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"},
    },
    opset_version=17,
)

import onnx

onnx_model = onnx.load("cpp_demo/model.onnx", load_external_data=False)
has_external = False
for initializer in onnx_model.graph.initializer:
    if (
        initializer.HasField("data_location")
        and initializer.data_location == onnx.TensorProto.EXTERNAL
    ):
        has_external = True
        break

if has_external:
    from onnx.external_data_helper import load_external_data_for_model

    load_external_data_for_model(onnx_model, "cpp_demo")
    onnx.save(onnx_model, "cpp_demo/model.onnx", save_as_external_data=False)

data_file = "cpp_demo/model.onnx.data"
if os.path.exists(data_file):
    os.remove(data_file)

model_size_mb = os.path.getsize("cpp_demo/model.onnx") / (1024 * 1024)
status = "self-contained" if not has_external else "converted to self-contained"
print(f"ONNX model saved to cpp_demo/model.onnx ({model_size_mb:.2f} MB, {status})")
