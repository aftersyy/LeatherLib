# LeatherLib

**100 leather specimens · 100 RGB photographs · 200 surface scans · 4,500 interaction recordings**

Each specimen has three recordings for each of 15 interaction conditions. Every recording pairs a visuotactile video with six-axis force and torque, five-dimensional motion, controller signals and frame-level timing.

## Download and open

1. Extract `LeatherLib_catalog.zip` into a working folder.
2. Extract `Leather_001.zip` into the same folder for the example, or select any combination of specimen archives. Merge the `data` and `checksums` folders.
3. In the working folder, run `python -m pip install numpy h5py opencv-python` and `python read_example.py`.

```text
data/Leather_001/
├── Static/
│   ├── Leather_001_rgb.bmp
│   ├── Leather_001_scan_01.h5
│   └── Leather_001_scan_02.h5
└── Dynamic/
    ├── P01/
    ├── P02/
    │   ├── Leather_001_P02_r01.h5
    │   ├── Leather_001_P02_r01.mp4
    │   └── ...
    └── ...
```

| Catalog | Unit | Content |
| --- | --- | --- |
| `specimens.csv` | One row per specimen | Texture, seven Shore A readings and paths to all three static files |
| `conditions.json` | One entry per condition | Ordered actions and target parameters |
| `trials.csv` | One row per recording | Video and HDF5 paths, frame and native sample counts |

## Find a trial

To inspect an entry without downloading any recordings, run `python read_example.py --catalog-only`.

```python
import csv
import json
from pathlib import Path

def catalog(filename):
    with open(filename, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

specimens = {s["specimen_id"]: s for s in catalog("specimens.csv")}
conditions = json.loads(Path("conditions.json").read_text(encoding="utf-8"))
r = next(t for t in catalog("trials.csv")
         if (t["specimen_id"], t["condition_code"], t["repeat_index"])
         == ("Leather_001", "P02", "1"))
print(conditions[r["condition_code"]]["steps"], r["h5_path"])
```

[FORMAT.md](FORMAT.md) explains the timestamps, coordinate frames, controller channels and masks. Use `frames/valid` before pairing an image with force and pose. Each archive includes SHA-256 checksums for its extracted files.

## Reuse

Data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the creators, dataset title, version and persistent identifier from the Science Data Bank record. The included Python example uses the MIT License in its source header.
