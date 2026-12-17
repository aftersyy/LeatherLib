# Optical flow and displacement-gradient eigenvalues

Both examples run offline on the released MP4 and HDF5 files with OpenCV, NumPy and SciPy. They need no vendor SDK, instrument serial number, sensor or GPU. The [hardness workflow](../README.md#hardness) has its own inputs and dependencies.

## Run from the repository root

Use a fresh Python 3.11 virtual environment for these examples. Install only the OpenCV wheel listed here to avoid conflicting providers of `cv2`. Extract the catalog and the specimen archives for Leather_006 and Leather_002 into the same dataset root. Each command writes to a new or empty directory outside the repository and dataset.

```shell
python -m pip install -r validation/visuotactile/requirements.txt
python -m validation.visuotactile.fig8 --dataset-root ../LeatherLib_Dataset --output-dir ../fig8
python -m validation.visuotactile.fig9 --dataset-root ../LeatherLib_Dataset --output-dir ../fig9
```

| Example | Required recordings | Main numerical files |
| --- | --- | --- |
| [Fig. 8](fig8.py) | Leather_006, P02, S07 and T02, repeat 1 | `frames.csv`, `vectors.csv`, `fields/*.npz` |
| [Fig. 9](fig9.py) | Leather_002, L2, repeat 2 | `key_nodes.csv`, `phases.csv`, `figure_data.npz` |

Both commands save reference candidates in `references.csv`, selected original frames in `raw/` and PNG, PDF and SVG plots in `figures/`. For an additional continuous 1 N example, run the Fig. 8 command with `--continuous` and a different output directory. It uses Leather_006, L2, repeat 1.

## Image coordinates and reference

[fields.py](fields.py) decodes zero-based video indices in sequence, converts BGR to grayscale, resizes to 320 × 240 by area averaging and applies the fixed affine calibration for these recordings. Among up to 24 early images, the reference minimizes the mean absolute distance to the pixelwise median of the resized images. Ties select the earliest candidate. Fig. 8 samples the first two seconds of the image monotonic clock using integer truncation. Fig. 9 samples joint-valid images in the first two seconds from the first valid frame using rounded indices.

Dense inverse search (OpenCV DIS, medium preset) operates on rows 48–207 and columns 48–271. Displacements are in rectified pixels, positive right and down. The [sensor mask](../hardness/optical/sensor_geometry.npz) defines the fixed pad boundary. Eroding it by five iterations and intersecting it with the crop defines the interior support. The two figures use different flow directions.

## Fig. 8 · Forward vectors

Each 4 N recording has an independent unloaded reference. The example selects the nearest valid frame to each listed time within 25 ms. For peak indentation it maximizes mean normal force over valid frame intervals between 15.70 and 21.56 s. The plotted force uses linear interpolation between adjacent force samples in the same clock segment, with a maximum gap of 20 ms. Normal force is the first two seconds’ median world Fz minus the current Fz.

Forward flow maps reference pixels to current pixels. At 8 px spacing, the code checks the interpolated endpoint support, a forward–backward closure error of at most 0.5 px, and a local 9 × 9 grayscale standard deviation of at least 2 in both images. Use `valid` to select accepted arrows. Plotting multiplies arrow lengths by 16 and saturates the colour scale at 6 px. The numerical exports retain the original magnitudes.

## Fig. 9 · Symmetric displacement gradient

The [stage table](../repeatability/reference/record_stage_windows.csv) supplies the outward twist, return and slide intervals. Sustained crossings of 0.2, 0.8 and 0.15 N locate loading, established load and release. The script samples eight joint-valid frames within 40 ms of the targets. Forces at each node use the mean world vector over its half-open HDF5 force interval after subtracting the first two seconds’ componentwise median. Fn is −Fz and Ft is the magnitude of the mean tangential vector. Motion traces start at zero relative to the first valid pose.

Flow maps the current image to the reference. The code smooths the zero-padded field with a Gaussian of σ = 1 px, differentiates at pixel spacing, then area-averages displacement and gradient components onto a 30 × 40 grid. Cells with pooled support above 0.999 are valid. Other cells contain NaN. For each valid cell the stored gradient has components `[du/dx, du/dy, dv/dx, dv/dy]` in that order. With those components denoted by a, b, c and d, the ordered eigenvalues of the symmetric part of the gradient are

```text
λmax = (a + d)/2 + sqrt(((a - d)/2)^2 + ((b + c)/2)^2)
λmin = (a + d)/2 - sqrt(((a - d)/2)^2 + ((b + c)/2)^2)
```

Both fields are dimensionless. All 16 maps use one symmetric colour range given by the pooled 99.5th percentile of absolute eigenvalues. The saved arrays retain the full range.

```python
import numpy as np

with np.load("../fig9/figure_data.npz") as data:
    i = 0
    valid = data["grid_mask"]
    print(data["video_index"][i], data["lambda_max"][i][valid].mean())
```

For other recordings, reuse the functions in [fields.py](fields.py) and select reference and analysis times for the new trial. The timing choices in the two entry points are specific to the listed records. Decoder, CPU and OpenCV builds can affect floating-point results.

## Synthetic checks

```shell
python -m unittest discover -s tests -p "test_visuotactile.py" -v
```

These tests cover translation, vector rejection, grid support, derivative order, symmetric eigenvalues and sustained force events.
