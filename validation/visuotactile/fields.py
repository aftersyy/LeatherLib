"""Image measurements in the coordinate system of the released recordings."""

import csv
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

# Fixed affine calibration from resized video pixels to rectified pad pixels.
AFFINE = np.array(
    [
        [0.9961946980917455, -0.08715574274765817, 17.64260313581113],
        [0.08715574274765817, 0.9961946980917455, 3.148078500814426],
    ]
)
ROI = np.s_[48:208, 48:272]
GEOMETRY = Path(__file__).resolve().parents[1] / "hardness" / "optical" / "sensor_geometry.npz"


def geometry():
    with np.load(GEOMETRY) as z:
        mask = z["valid_mask"].astype(bool)
    support = np.zeros_like(mask)
    support[ROI] = binary_erosion(mask, iterations=5)[ROI]
    return mask, support


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_images(path, refs, indices):
    """Sequential MP4 decode using zero-based video indices, independent of frame rate."""
    frames = set(map(int, indices))
    wanted = frames.union(refs)
    small, raw = {}, {}
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(max(wanted) + 1):
            if not cap.grab():
                raise ValueError(f"Decode failed at frame {i} in {path}")
            if i in wanted:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {i}")
                small[i] = cv2.resize(
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                    (320, 240),
                    interpolation=cv2.INTER_AREA,
                )
                if i in frames:
                    raw[i] = image
    finally:
        cap.release()
    stack = np.stack([small[i] for i in refs])
    scores = np.abs(stack.astype(float) - np.median(stack, axis=0)).mean(axis=(1, 2))
    ref = int(refs[np.argmin(scores)])
    return (
        ref,
        scores,
        raw,
        {
            i: cv2.warpAffine(small[i], AFFINE, (320, 240), flags=cv2.INTER_LINEAR)
            for i in frames | {ref}
        },
    )


def flow(source, target, mask):
    """DIS flow from source pixels to target pixels, padded outside the ROI."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    result = np.zeros((240, 320, 2), np.float32)
    result[ROI] = dis.calc(
        np.ascontiguousarray(source[ROI]), np.ascontiguousarray(target[ROI]), None
    )
    result[~mask] = 0
    if not np.isfinite(result).all():
        raise ValueError("Non-finite optical flow")
    return result


def local_std(image):
    a = image.astype(np.float32)
    return np.sqrt(np.maximum(cv2.blur(a * a, (9, 9)) - cv2.blur(a, (9, 9)) ** 2, 0))


def vector_quality(reference, current, forward, reverse, support):
    """Evaluate reverse flow and texture at the endpoint of each forward vector."""
    y, x = np.indices(reference.shape, dtype=np.float32)
    x += forward[:, :, 0]
    y += forward[:, :, 1]

    def sample(img):
        return cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    error = np.linalg.norm(forward + sample(reverse), axis=2)
    endpoint = sample(support.astype(np.float32)) > 0.999
    sd0 = local_std(reference)
    sd1 = sample(local_std(current))
    valid = support & endpoint & (error <= 0.5) & (sd0 >= 2) & (sd1 >= 2)
    return error, sd0, sd1, endpoint, valid


def symmetric_eigen(gradient):
    """Ordered eigenvalues of the symmetric part of a 2-by-2 displacement gradient."""
    a, b, c, d = np.moveaxis(gradient, -1, 0)
    radius = np.sqrt(((a - d) / 2) ** 2 + ((b + c) / 2) ** 2)
    return (a + d) / 2 + radius, (a + d) / 2 - radius


def grid_fields(inverse, support):
    """Smooth and differentiate in pixel units before area averaging on 40 x 30 cells."""
    smoothed = gaussian_filter(inverse.astype(float), sigma=(1, 1, 0), mode="reflect")
    dy, dx = np.gradient(smoothed, axis=(0, 1))
    gradient = np.stack([dx[..., 0], dy[..., 0], dx[..., 1], dy[..., 1]], axis=-1)

    def pool(a):
        return cv2.resize(a[ROI].astype(np.float32), (40, 30), interpolation=cv2.INTER_AREA)

    valid = pool(support) > 0.999
    disp, grad = pool(smoothed), pool(gradient)
    disp[~valid] = np.nan
    grad[~valid] = np.nan
    high, low = symmetric_eigen(grad)
    return valid, disp, grad, high, low


def setup(description, continuous=False):
    import argparse
    from leatherlib.io import Dataset

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    if continuous:
        parser.add_argument(
            "--continuous", action="store_true", help="Use the separate 1 N L2 example"
        )
    args = parser.parse_args()
    data = Dataset(args.dataset_root)
    out = args.output_dir.resolve()
    if any(out.is_relative_to(root) for root in (data.root, Path(__file__).resolve().parents[2])):
        parser.error("Choose a directory outside the dataset and the code repository.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty output directory.")
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    return data, out, args
