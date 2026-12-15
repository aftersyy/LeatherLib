"""Print a supported frame with native controller rows and six-axis force samples."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leatherlib import Dataset, frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--specimen", default="Leather_001")
    p.add_argument("--condition", default="P02")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--frame", type=int, default=1000)
    p.add_argument("--catalog-only", action="store_true")
    a = p.parse_args()
    ds = Dataset(a.root)
    trial = ds.trial(a.specimen, a.condition, a.repeat)
    print(ds.specimens[a.specimen])
    print(ds.conditions[a.condition])
    print(trial)
    if a.catalog_only:
        return
    with ds.open(trial) as h:
        sample = frame(h, a.frame)
    print("Pose", sample["pose"])
    print("Force rows [start, stop)", sample["force_range"])
    print("Force samples", sample["force_world"])
    print("Motion rows", sample["motion_rows"])
    print("Controller steps", sample["controls"]["step_pos"])


if __name__ == "__main__":
    main()
