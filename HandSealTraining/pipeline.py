"""凡人手印分类训练、测试和导出入口。"""

import argparse
import json
from pathlib import Path

from hand_seals.config import DEFAULT_RUN, HOLDOUT_DATA, LABELS_PATH, THRESHOLD, TRAIN_DATA, load_labels


def main():
    parser = argparse.ArgumentParser(description="凡人手型 MobileNetV3-Small 训练流程")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="按整组采集划分训练和验证并微调")
    train.add_argument("--data", type=Path, default=TRAIN_DATA)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=0.0003)
    train.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict", help="使用摄像头或单张图像预览")
    predict.add_argument("--camera", type=int, default=0)
    predict.add_argument("--image", type=Path)
    evaluate = commands.add_parser("evaluate", help="测试独立录制批次，可比较上一版")
    evaluate.add_argument("--data", type=Path, default=HOLDOUT_DATA)
    evaluate.add_argument("--baseline", type=Path, help="上一版 gestures.pt，类别与顺序须一致")
    export = commands.add_parser("export", help="输出经 ONNX Runtime 校验的 Unity 文件")
    for command in (train, predict, evaluate, export):
        command.add_argument("--labels", type=Path, default=LABELS_PATH)
        command.add_argument("--run", type=Path, default=DEFAULT_RUN)
    for command in (predict, evaluate, export):
        command.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    try:
        labels = tuple(load_labels(args.labels))
        args.checkpoint = args.run / "gestures.pt"
        if hasattr(args, "threshold") and not 0 <= args.threshold <= 1:
            raise ValueError("--threshold 须在 0 到 1 之间。")
        if args.command == "train":
            from hand_seals.training import train as fit

            if args.checkpoint.exists():
                raise ValueError("此模型版本已存在。请用 --run 为本次训练指定新目录。")
            fit(args, labels=labels)
            metrics = args.checkpoint.with_suffix(".metrics.json")
            report = json.loads(metrics.read_text(encoding="utf-8"))
            report["data_root"] = str(args.data.resolve())
            metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        elif args.command == "evaluate":
            from hand_seals.evaluation import evaluate as test

            test(args, labels)
        elif args.command == "export":
            from hand_seals.exporting import export_model

            export_model(args, labels)
        elif args.image:
            from hand_seals.model import predict_image

            predict_image(args.image, args.checkpoint, args.threshold, labels=labels)
        else:
            from hand_seals.camera import run_camera

            run_camera(args, labels=labels)
    except (OSError, ValueError, ImportError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
