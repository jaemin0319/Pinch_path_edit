"""Stand-in for mujoco_sim/seg/yoloe_worker.py in tests: the same socket protocol, masks from a file, no torch.

--masks FILE.npz: arrays named "<track>:<label>" ((h, w) bool), answered for every frame. --fail-load: report a
load error instead of the hello. --slow S: wait S seconds before each answer.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing.connection import Client

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--model", default="fake")
    ap.add_argument("--vocab", default="")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--weights-dir", default="")
    ap.add_argument("--masks", default=os.environ.get("FAKE_SEG_MASKS", ""))
    ap.add_argument("--fail-load", action="store_true", default=bool(os.environ.get("FAKE_SEG_FAIL")))
    ap.add_argument("--slow", type=float, default=float(os.environ.get("FAKE_SEG_SLOW", "0")))
    a = ap.parse_args()
    conn = Client(a.socket, family="AF_UNIX", authkey=os.environ.pop("PINCH_SEG_KEY", "").encode())
    if a.fail_load:
        conn.send_bytes(json.dumps({"error": "weights not found: fake"}).encode())
        return 2
    masks = []
    if a.masks:
        with np.load(a.masks) as z:
            for name in z.files:
                track, label = name.split(":", 1)
                masks.append((int(track), label, z[name].astype(bool)))
    conn.send_bytes(json.dumps({"proto": 1, "model": a.model, "vocab": a.vocab.split(","), "device": "fake",
                                "load_s": 0.0}).encode())
    while True:
        try:
            head = json.loads(conn.recv_bytes())
            if head.get("quit"):
                return 0
            conn.recv_bytes()
        except (EOFError, OSError):
            return 0
        time.sleep(a.slow)
        objs, out = [], []
        for track, label, m in masks:
            if m.shape != (head["h"], head["w"]) or not m.any():
                continue
            ys, xs = np.nonzero(m)
            objs.append({"track": track, "label": label, "conf": 0.9,
                         "box": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]})
            out.append(np.packbits(m, axis=None).tobytes())
        conn.send_bytes(json.dumps({"id": head.get("id"), "ms": 1.0, "objects": objs}).encode())
        for b in out:
            conn.send_bytes(b)


if __name__ == "__main__":
    sys.exit(main())
