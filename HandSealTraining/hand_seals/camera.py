from math import ceil
from time import monotonic
from uuid import uuid4




def run_camera(args, *, cropper=None, labels, continuous=False, countdown=0.0):
    import cv2

    collecting = args.command == "collect"
    recorded = 0
    recording = False
    next_capture = 0.0
    countdown_ends = 0.0
    label = args.label if collecting else None
    if collecting:
        folder = args.data / label / uuid4().hex[:12]
    else:
        import torch
        from PIL import Image

        from .model import classify, image_transform, load_model

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model = load_model(args.checkpoint, labels=labels)
        transform = image_transform()

    camera = cv2.VideoCapture(args.camera)
    if continuous:
        window = f"Hand seals | 1-{len(labels)}: select | Space: record/pause | Esc: exit"
    elif collecting:
        window = "Hand seals | Space: record/pause | Q: exit"
    else:
        window = "Hand seals | Preview | Q: exit"
    try:
        if not camera.isOpened():
            raise ValueError(f"Could not open camera {args.camera}.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("Could not read a camera frame.")
            if collecting:
                now = monotonic()
                if recording and now >= next_capture:
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"{recorded + 1:04d}.jpg"
                    ok, buffer = cv2.imencode(".jpg", frame)
                    if not ok:
                        raise ValueError("Could not encode the camera frame.")
                    path.write_bytes(buffer.tobytes())
                    recorded += 1
                    next_capture = now + args.interval
                    if recorded >= args.samples:
                        if not continuous:
                            break
                        recording = False
                if recording and now < countdown_ends:
                    status = f"Get ready: {ceil(countdown_ends - now)}"
                elif recording:
                    status = "Recording"
                elif recorded == args.samples:
                    status = "Batch complete"
                elif recorded:
                    status = "Paused"
                else:
                    status = "Ready"
                caption = f"{label}: {recorded}/{args.samples} | {status}"
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                if cropper is not None:
                    image = cropper(image)
                tensor = transform(image)
                label, score, _ = classify(model, tensor, args.threshold)
                caption = f"{label} ({score:.0%})"
            cv2.putText(frame, caption, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (40, 240, 40), 2)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xff
            if (key == 27 or (not continuous and key == ord("q"))
                    or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1):
                break
            if continuous and ord("1") <= key < ord("1") + len(labels):
                selected = labels[key - ord("1")]
                if label != selected:
                    if recorded:
                        print(f"Saved {recorded} images to {folder}")
                    label = selected
                    folder = args.data / label / uuid4().hex[:12]
                    recorded = 0
                    recording = False
            if collecting and key == ord(" "):
                if continuous and recorded >= args.samples:
                    print(f"Saved {recorded} images to {folder}")
                    folder = args.data / label / uuid4().hex[:12]
                    recorded = 0
                if not recording:
                    if countdown > 0:
                        countdown_ends = monotonic() + countdown
                        next_capture = countdown_ends
                    elif continuous:
                        next_capture = 0.0
                recording = not recording
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if collecting and recorded:
            print(f"Saved {recorded} images to {folder}")

