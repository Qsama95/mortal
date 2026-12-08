"""凡人摄像头采集入口，可在 PyCharm 中直接运行。"""

import argparse
from math import isfinite
from pathlib import Path

from hand_seals.camera import run_camera
from hand_seals.config import (
    CAPTURE_COUNTDOWN,
    CAPTURE_INTERVAL,
    CAPTURE_SAMPLES,
    HOLDOUT_DATA,
    LABELS_PATH,
    TRAIN_DATA,
    load_labels,
)


def main():
    parser = argparse.ArgumentParser(
        description="凡人五行起手式采集。用数字键选手印，空格开始或暂停，Esc 退出。")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号")
    parser.add_argument("--holdout", action="store_true", help="保存为独立测试批次")
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--samples", type=int, default=CAPTURE_SAMPLES,
                        help=f"每组采集张数（默认 {CAPTURE_SAMPLES}）")
    parser.add_argument("--interval", type=float, default=CAPTURE_INTERVAL,
                        help=f"采样间隔，单位为秒（默认 {CAPTURE_INTERVAL}）")
    parser.add_argument("--countdown", type=float, default=CAPTURE_COUNTDOWN,
                        help=f"录制前倒计时，单位为秒（默认 {CAPTURE_COUNTDOWN}）")
    args = parser.parse_args()
    args.command = "collect"
    args.label = "none"
    args.data = HOLDOUT_DATA if args.holdout else TRAIN_DATA
    try:
        if args.samples < 1:
            raise ValueError("--samples 至少为 1。")
        if not isfinite(args.interval) or args.interval <= 0:
            raise ValueError("--interval 须为正数。")
        if not isfinite(args.countdown) or args.countdown < 0:
            raise ValueError("--countdown 须为非负数。")
        labels = load_labels(args.labels, allow_none_only=True)
        if len(labels) > 9:
            raise ValueError("当前采集窗口支持 1–9 键，含 none 最多可选 9 类。")
        print(f"保存位置 {args.data}")
        for key, (label, display) in enumerate(labels.items(), start=1):
            print(f"{key}. {label}  {display}")
        print("点击摄像头窗口后按数字换手型，空格开始或暂停，Esc 退出。")
        run_camera(args, labels=tuple(labels), continuous=True, countdown=args.countdown)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
