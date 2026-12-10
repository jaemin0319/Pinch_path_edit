"""Live segmentation worker: YOLOE-26 (text-prompt instance masks) + ByteTrack ids, for pinch_sim --seg yoloe.

It runs in its own environment, because the simulator's venv is pinned and has no torch:
    bash mujoco_sim/scripts/setup_seg.sh     -> ../.venv-seg and the weights in ~/.cache/pinch_khu/seg
The simulator starts it (pinch_sim.live_objects.SegWorker) and connects over an AF_UNIX socket
(multiprocessing.connection; the per-run key comes in $PINCH_SEG_KEY). Only JSON and raw bytes cross the socket,
never pickles: the two environments have different numpy versions.

    worker -> sim   JSON {"proto": 1, "model", "vocab", "device", "load_s"}               once, when ready
    sim -> worker   JSON {"id", "w", "h"}, then the BGR frame as bytes (h * w * 3, uint8)   per frame
    worker -> sim   JSON {"id", "ms", "objects": [{"track", "label", "conf", "box": [x0, y0, x1, y1]}]},
                    then per object np.packbits of its (h, w) mask at the frame's size        per frame
    sim -> worker   JSON {"quit": true}, or the socket closes                                -> exit

Names: the vocabulary is the text prompt (open vocabulary, but only these words come back). A track keeps the name
it got most often (the same bottle came back as "cup" in 1 of 6 frames, 2026-12-07), so a label does not flicker.
"""
import argparse
import collections
import json
import os
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

PROTO = 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--model", default="yoloe-26l-seg")
    ap.add_argument("--vocab", required=True, help="comma-separated names (the text prompt)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--weights-dir", default=str(Path.home() / ".cache" / "pinch_khu" / "seg"))
    ap.add_argument("--no-track", action="store_true", help="plain detection, no ids")
    ap.add_argument("--fp32", action="store_true", help="full precision (default half: 366 instead of 488 MiB of GPU "
                                                        "memory and 13 instead of 18 ms, the same objects; 2026-12-07)")
    a = ap.parse_args()
    os.nice(5)                                   # under the simulator and the arm program
    key = os.environ.pop("PINCH_SEG_KEY", "").encode()
    conn = Client(a.socket, family="AF_UNIX", authkey=key)

    t0 = time.perf_counter()
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from ultralytics import YOLOE
    from ultralytics.utils import SETTINGS, ops
    SETTINGS.update({"sync": False})            # no usage analytics from a lab machine
    wdir = Path(a.weights_dir)
    weights = wdir / f"{a.model}.pt"
    if not weights.exists():
        conn.send_bytes(json.dumps({"error": f"weights not found: {weights} (run mujoco_sim/scripts/setup_seg.sh)"})
                        .encode())
        return 2
    os.chdir(wdir)                               # the text encoder (mobileclip) is looked up / cached here
    vocab = [v.strip() for v in a.vocab.split(",") if v.strip()]
    model = YOLOE(str(weights))
    model.set_classes(vocab)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    blank = np.zeros((480, 640, 3), np.uint8)
    half = torch.cuda.is_available() and not a.fp32
    for _ in range(3):                           # first calls build the CUDA kernels
        model.predict(blank, imgsz=a.imgsz, conf=a.conf, verbose=False, half=half)
    conn.send_bytes(json.dumps({"proto": PROTO, "model": a.model, "vocab": vocab, "device": device, "half": half,
                                "load_s": round(time.perf_counter() - t0, 2)}).encode())

    votes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    seen: dict[int, int] = {}                    # track -> last frame number (old tracks are forgotten)
    frame = 0
    while True:
        try:
            head = json.loads(conn.recv_bytes())
            if head.get("quit"):
                return 0
            buf = conn.recv_bytes()
        except (EOFError, OSError):
            return 0
        t = time.perf_counter()
        frame += 1
        if frame % 300 == 0:
            for tid in [k for k, f in seen.items() if frame - f > 300]:
                votes.pop(tid, None)
                seen.pop(tid, None)
        w, h = int(head["w"]), int(head["h"])
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        if a.no_track:
            r = model.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False, half=half)[0]
        else:
            r = model.track(img, persist=True, tracker="bytetrack.yaml", imgsz=a.imgsz, conf=a.conf, verbose=False,
                            half=half)[0]
        objs, masks = [], []
        if r.masks is not None and len(r.boxes):
            full = r.masks.data
            if tuple(full.shape[1:]) != (h, w):
                full = ops.scale_masks(full[None].float(), (h, w))[0]
            full = (full > 0.5).cpu().numpy()
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
            for k, (box, c, p, tid) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                                     r.boxes.conf.cpu().numpy(), ids)):
                label = vocab[int(c)] if int(c) < len(vocab) else str(int(c))
                if tid is not None:
                    seen[tid] = frame
                    votes[tid][label] += 1
                    label = votes[tid].most_common(1)[0][0]
                objs.append({"track": tid, "label": label, "conf": round(float(p), 3),
                             "box": [round(float(v), 1) for v in box]})
                masks.append(np.packbits(full[k], axis=None).tobytes())
        try:
            conn.send_bytes(json.dumps({"id": head.get("id"), "ms": round((time.perf_counter() - t) * 1000, 1),
                                        "objects": objs}).encode())
            for m in masks:
                conn.send_bytes(m)
        except (EOFError, OSError):
            return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:                    # Ctrl+C in the simulator's terminal: leave quietly
        sys.exit(0)
