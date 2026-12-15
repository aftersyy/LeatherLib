# LeatherLib file format

The data are organized by specimen. Each specimen has one `Static/` folder and one `Dynamic/` folder.

The Python examples below use `r` and `specimens` from the [README](README.md) and require the corresponding data files.

## Identifiers and units

`specimen_id` identifies a physical specimen. Display names can repeat. The recording key is `(specimen_id, condition_code, repeat_index)` within a release. Repeats 1–3 identify the three selected recordings for a condition. Their numbering carries no acquisition order. Paths are relative to the dataset root.

`conditions.json` stores the nominal admittance-control protocol. Read `steps` in array order. P01–P02 specify indentation, S01–S08 sliding, T01–T02 torsion and L1–L3 ordered sequences. The transverse axis is X and the longitudinal axis is Y. Step parameters give targets in N, mm, ms, mm/s, degrees and degrees/s. A step can occur at multiple contact sites within a recording. For example, a P02 recording covers three press sites. Across specimens, the release retains the three selected recordings per condition after acquisition screening. Where fewer than three primary recordings were selected, remaining slots were filled from available acquisitions.

## Read one frame

Use `h5py` for HDF5 and `opencv-python` for video. This example reads encoded frame 1000 of Leather_001, P02, repeat 1. Frame indices start at zero.

```python
import cv2
import h5py

i = 1000
with h5py.File(r["h5_path"], "r") as h:
    fr = h["frames"]
    if not fr["valid"][i]:
        raise ValueError(fr["reason"].asstr()[i])
    index = int(fr["video_index"][i])
    start = int(fr["force_start_index"][i])
    stop = int(fr["force_stop_index"][i])
    wrench = h["force/world"][start:stop]
    pose = fr["pose"][i]

video = cv2.VideoCapture(r["video_path"])
try:
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, image_bgr = video.read()
    if not ok:
        raise OSError(r["video_path"])
finally:
    video.release()

print(image_bgr.shape, wrench.shape, pose.shape)  # (720, 1280, 3) (16, 6) (5,)
```

## Recording HDF5

The three stream lengths in `trials.csv` are independent. T = `image_frames`, F = `force_rows`, M = `motion_rows`.

| Path | Shape | Meaning |
| --- | --- | --- |
| `force/raw`, `force/world` | F × 6 | Sensor frame and acquisition software world frame. Fx, Fy, Fz in N, Mx, My, Mz in N·m. |
| `motion/pose` | M × 5 | Device-frame x, y, z in mm, yaw and pitch in degrees. |
| `force/time_us`, `motion/time_us` | F, M | Unwrapped microcontroller timestamps. Each stream also stores native `tick_us` and clock `segment_id`. |
| `frames/video_index` | T | Zero-based position in the MP4. SDK and stream counters are stored separately. |
| `frames/valid`, `frames/reason` | T | Boolean temporal support and reason code. Separate flags cover mapping, force and motion. |
| `frames/force_start_index`, `frames/force_stop_index` | T | Zero-based row range [start, stop) in both force arrays. The stop is exclusive. Invalid bounds use −1. |
| `frames/pose` | T × 5 | Pose interpolated at the mapped image-ready time. Positions use linear interpolation and angles follow the shortest path. |

Preserve frame positions when handling missing values. Use `frames/valid` to select frames supported by both signals. A valid mapping describes time support only. `force/status` preserves device status. `motion/pose_valid` identifies finite calculated poses. `motion/time_valid`, `homed_mask`, `can_ready` and `sensor_status` carry separate time and device states.

`frames/image_monotonic_ns` marks host image readiness. `frames/clock` stores the affine mapping for each clock segment. Within a segment, subtract `monotonic_origin_ns` and `intercept_relative_ns` from the host observation, divide by `slope_ns_per_us` and add `mcu_origin_us` to obtain `frames/mcu_time_us_estimated`. The two motion indices and `motion_weight` identify the interpolation samples. Use MP4 presentation timestamps for playback. The duration of a recording can be summarized by summing finite mapped time spans within segments.

## Native motion and controls

All 15 conditions live under the specimen's `Dynamic/` folder. One recording can contain several sites and protocol steps. `motion/pose` contains measurements in physical units. Each array in `motion/control` has M rows on the same clock, with no interpolation or resampling.

| Path below `motion/control` | Shape | Native value |
| --- | --- | --- |
| `step_pos`, `step_target` | M × 3 | Reported step position and commanded target in steps |
| `can_pos`, `can_target`, `can_vel` | M × 3 | CAN position, target and velocity in controller units |
| `can_torque`, `can_cmd_torque` | M × 3 | Reported and commanded torque in controller units |
| `force_iq_bias`, `force_iq_feedforward`, `force_iq_normal`, `force_iq_pitch`, `force_iq_sensor` | M × 2 | Controller current terms in native units |

The original controller channel order is preserved. To inspect the control rows bracketing frame i, use `frames/motion_left_index[i]` and `frames/motion_right_index[i]` after checking `frames/motion_valid[i]`. `frames/motion_weight` gives the interpolation fraction for the pose. Control channels retain their native integer values.

## Timing inputs

`frames/image_unix_ns` is a wall-clock observation. `frames/image_monotonic_ns` is the host image-ready observation used for clock fitting. Exposure time and absolute hardware synchronization accuracy are uncalibrated. Within each continuous segment, neighboring image times define force windows at their midpoints. `frames/force_window_start_us` and `force_window_stop_us` store the boundaries. `frames/segment_id` identifies a clock segment. Invalid indices can be −1 and missing estimates can be NaN.

`frames/clock` stores one row per clock segment, with fit coefficients, validity, host-time limits, fit residuals and threshold attributes. `frames/clock/packets` stores transport times, packet sequence and type, tick limits, receive chunk and packet reference. The two native streams preserve `packet_ref` to identify the corresponding packets. Clock and connection IDs are local to a recording. `frames/frame_seq` uses −1 if the stream counter is absent. `frames/sdk_fid` is a device counter.

## Surface scans

`rgb_path` points to a BMP surface photograph. Each scan has its own HDF5 file in the profiler coordinate system. The RGB, profiler and motion coordinate systems have no shared spatial registration.

```python
s = specimens[r["specimen_id"]]
with h5py.File(s["scan_01_path"], "r") as scan:
    xyz_mm = scan["xyz_mm"][:]
    z_mm = scan["grid/z_mm"][:]
    measured = scan["grid/valid_mask"][:].astype(bool)
```

`xyz_mm` contains the exported N × 3 point set. For dense surface work, use the measured grid with `x_axis_mm` and `y_axis_mm`. `x_lines_mm` holds per-line X coordinates. `sdk_y_mm` holds the scanner's secondary grid. `brightness_u8` is scanner intensity. The number of exported points can differ from the number of measured grid cells.

## Specimen attributes

`micro_grain_class` describes fine surface features. Values are `smooth`, `micro_pored` and `granular`. `macro_relief_class` describes larger relief independently. Values are `unembossed`, `soft_edged_relief` and `sharp_relief`.

`shore_a_01` through `shore_a_07` are seven Shore A durometer readings. To compute a trimmed mean, discard one minimum and one maximum and average the remaining five readings.
