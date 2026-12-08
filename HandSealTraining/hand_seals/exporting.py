import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

from .config import IMAGE_SIZE
from .model import image_transform, load_model


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def export_model(args, labels):
    output = args.run / "unity"
    if output.exists():
        raise ValueError(f"导出目录已存在：{output}。每个模型版本保留自己的导出文件。")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = load_model(args.checkpoint, labels=labels)
    fixture = Path(__file__).with_name("reference-input.png")
    with Image.open(fixture) as photo:
        image = photo.convert("RGB")
    sample = image_transform()(image)[None]
    with torch.inference_mode():
        expected = model(sample).numpy()
    with TemporaryDirectory(dir=args.run) as workspace:
        staged = Path(workspace) / "unity"
        staged.mkdir()
        onnx_path = staged / "hand-seals.onnx"
        torch.onnx.export(model, (sample,), str(onnx_path), input_names=["images"],
                          output_names=["logits"], opset_version=15, dynamo=False)
        onnx.checker.check_model(str(onnx_path), full_check=True)
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        actual, = session.run(["logits"], {"images": sample.numpy()})
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=3e-4)
        del session
        contract = {
            "labels": list(labels), "none_index": labels.index("none"),
            "input": {"name": "images", "shape": list(sample.shape), "dtype": "float32",
                      "layout": "NCHW", "color": "RGB", "range": [0, 1],
                      "resize": "bilinear, full frame, no crop, no padding, no mirror"},
            "output": {"name": "logits", "shape": [1, len(labels)], "dtype": "float32"},
            "opset": 15, "default_confidence_threshold": args.threshold,
            "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        }
        edge = IMAGE_SIZE - 1
        corners = [(0, 0), (edge, 0), (0, edge), (edge, edge)]
        smoke = {"image": "hand-seals-smoke.png",
                 "rgb_8bit_samples_xy": [{"x": x, "y": y, "rgb": list(image.getpixel((x, y)))}
                                        for x, y in corners],
                 "logits": actual[0].tolist(),
                 "probabilities": torch.from_numpy(actual).softmax(1)[0].tolist()}
        write_json(staged / "hand-seals.json", contract)
        write_json(staged / "hand-seals-smoke.json", smoke)
        copyfile(fixture, staged / "hand-seals-smoke.png")
        staged.rename(output)
    print(f"ONNX checker and PyTorch parity passed: {output}")
