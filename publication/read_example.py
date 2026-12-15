# MIT License
#
# Copyright (c) 2026 LeatherLib contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Read a video frame, physical pose, native control rows and force samples."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--specimen", default="Leather_001")
    parser.add_argument("--condition", default="P02")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--frame", type=int, default=1000)
    parser.add_argument(
        "--catalog-only", action="store_true", help="Look up a trial using only the CSV index"
    )
    args = parser.parse_args()
    with (args.root / "trials.csv").open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (r["specimen_id"], r["condition_code"], int(r["repeat_index"]))
            == (args.specimen, args.condition, args.repeat)
        ]
    if len(rows) != 1:
        parser.error("Choose one trial from trials.csv")
    r = rows[0]
    if args.catalog_only:
        print(r)
        return
    if not all((args.root / r[k]).is_file() for k in ("h5_path", "video_path")):
        parser.error(f"Extract {args.specimen}.zip next to the catalog or use --catalog-only")
    import cv2
    import h5py

    with h5py.File(args.root / r["h5_path"], "r") as h:
        i = args.frame
        a = h["frames"]
        if not 0 <= i < len(a["valid"]):
            parser.error("Frame index out of range")
        if not a["valid"][i]:
            parser.error(a["reason"].asstr()[i])
        idx = int(a["video_index"][i])
        start = int(a["force_start_index"][i])
        stop = int(a["force_stop_index"][i])
        print("Force rows", start, stop, h["force/world"][start:stop].shape)
        print("Pose (mm, degrees)", a["pose"][i])
        for j in sorted({int(a[k][i]) for k in ["motion_left_index", "motion_right_index"]}):
            print(
                "Native controller row",
                j,
                {
                    k: h["motion/control/" + k][j].tolist()
                    for k in ["step_pos", "step_target", "can_pos"]
                },
            )
    video = cv2.VideoCapture(str(args.root / r["video_path"]))
    try:
        if not video.set(cv2.CAP_PROP_POS_FRAMES, idx):
            raise OSError("Video seek failed")
        ok, image = video.read()
        if not ok or abs(video.get(cv2.CAP_PROP_POS_FRAMES) - idx - 1) > 0.5:
            raise OSError("Video decode failed")
        print("Visuotactile image (BGR)", idx, image.shape)
    finally:
        video.release()


if __name__ == "__main__":
    main()
