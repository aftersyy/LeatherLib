# LeatherLib

Python tools for 100 leather specimens, 15 interaction conditions and 4,500 multimodal recordings. Each trial pairs a visuotactile MP4 with native force and motion measurements, motor control channels and frame-level timing in HDF5.

## Get started

Use Python 3.11. Run commands from the root of this repository.

```shell
python -m pip install -r requirements.txt
```

Extract `LeatherLib_catalog.zip` and the specimen archives of interest into the same folder, shown here as `../LeatherLib_Dataset`. The catalog alone supports specimen and condition lookup.

```shell
python examples/read_trial.py ../LeatherLib_Dataset --catalog-only
python examples/read_trial.py ../LeatherLib_Dataset --specimen Leather_001 --condition P02 --repeat 1 --frame 1000
python examples/read_surface.py ../LeatherLib_Dataset --specimen Leather_001 --scan 1
python examples/plot_alignment.py ../LeatherLib_Dataset ../alignment.png
```

### Use a frame

```python
from leatherlib import Dataset, frame

ds = Dataset("../LeatherLib_Dataset")
r = ds.trial("Leather_001", "P02", 1)
with ds.open(r) as h:
    sample = frame(h, 1000)
    print(sample["video_index"], sample["force_range"])
    print(sample["pose"], sample["controls"]["step_target"])
```

The frame index refers to the corresponding MP4. Force samples retain their native time resolution. The five-dimensional pose is interpolated at image-ready time. Controller readings come from the bracketing native motion rows. See the [format guide](publication/FORMAT.md) for units, clocks and missing values.

## Processing

| Goal | Entry |
| --- | --- |
| Refit clock segments and compare 27 published alignment arrays | [recompute_alignment.py](processing/recompute_alignment.py) |
| Export a per-frame CSV with force intervals, statistics and poses | [export_aligned_frames.py](processing/export_aligned_frames.py) |
| Compute contact candidates, stage intersections and scan support | [derive_annotations.py](processing/derive_annotations.py) |
| Compute optical flow and displacement-gradient eigenvalues from MP4 and HDF5 (Figs. 8 and 9, SDK-free) | [Visuotactile analysis](validation/visuotactile/README.md) |
| Reproduce motion repeatability and hardness experiments | [Validation guide](validation/README.md) |
| Convert the original package and verify checksums | [Build guide](BUILD.md) |

```shell
python -m processing.recompute_alignment ../LeatherLib_Dataset/data/Leather_001/Dynamic/P02/Leather_001_P02_r01.h5
python -m processing.export_aligned_frames --input-h5 ../LeatherLib_Dataset/data/Leather_001/Dynamic/P02/Leather_001_P02_r01.h5 --output-csv ../frames.csv
```

## Tests

```shell
python -m pip install -r requirements-validation.txt
python -m unittest discover -s tests -v
```

Tests generate temporary streams and assemble one specimen with all 45 trials. No external data are needed for the tests.

## Licensing

Original software is distributed under the [MIT License](LICENSE). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the research data, numerical reference files and dataset documentation. Cite the authors and version specified in the Science Data Bank record. Third-party software remains subject to its own terms. The optional step that regenerates hardness response measurements from video uses a separately obtained FM SDK.
