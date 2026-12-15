import cv2
import numpy as np


def sample_bilinear(image, points):
    q = np.asarray(points, dtype=np.float32)
    flat = q.reshape(-1, 2)
    source = np.asarray(image, dtype=np.float32)
    if q.ndim == 3:
        values = cv2.remap(
            source,
            q[..., 0],
            q[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float("nan"),
        )
    else:
        # OpenCV remap requires each destination dimension <32767. Dense masked
        # vectors can exceed that limit, so keep chunks below the API limit.
        parts = [
            cv2.remap(
                source,
                part[:, 0, None],
                part[:, 1, None],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            ).reshape(-1)
            for part in np.array_split(flat, max(1, int(np.ceil(len(flat) / 30000))))
        ]
        values = np.concatenate(parts)
    return values.reshape(q.shape[:-1])


def brightness_affine(
    reference_values,
    current_values,
    iterations=3,
    huber_k=1.345,
    low_contrast_threshold=1.0,
    mad_floor=1.0,
):
    """Diagnostic robust current≈a*warped_reference+b; no illumination truth claim."""
    x = np.asarray(reference_values, float)
    y = np.asarray(current_values, float)
    good = np.isfinite(x) & np.isfinite(y)
    x = x[good]
    y = y[good]
    spread = float(np.std(x)) if len(x) else np.nan
    warning = not np.isfinite(spread) or spread < low_contrast_threshold
    if len(x) < 8:
        return dict(
            gain=np.nan,
            offset=np.nan,
            mae=np.nan,
            count=len(x),
            reference_std_gray=spread,
            low_contrast_warning=warning,
        )
    design = np.column_stack([x, np.ones(len(x))])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    for _ in range(iterations):
        residual = y - design @ coef
        scale = max(float(mad_floor), 1.4826 * np.median(abs(residual - np.median(residual))))
        w = np.minimum(1.0, huber_k * scale / np.maximum(abs(residual), 1e-12))
        coef = np.linalg.lstsq(design * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]
    return dict(
        gain=float(coef[0]),
        offset=float(coef[1]),
        mae=float(np.mean(abs(y - design @ coef))),
        count=len(x),
        reference_std_gray=spread,
        low_contrast_warning=warning,
    )


def backward_forward_consistency(backward, forward, valid_mask):
    """At current p, f_back(p)+f_forward(p+f_back(p)); processed pixels.

    Both fields must come from separately reset same-DIS-wrapper calculations.
    This is numerical consistency, not physical motion accuracy.
    """
    h, w = valid_mask.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    p = np.stack([xx, yy], axis=-1).astype(float)
    backward = np.asarray(backward, float)
    q = p + backward
    fu = sample_bilinear(np.asarray(forward)[..., 0], q)
    fv = sample_bilinear(np.asarray(forward)[..., 1], q)
    safe = np.asarray(valid_mask, bool) & (
        sample_bilinear(np.asarray(valid_mask, np.float32), q) > 0.999
    )
    residual = backward + np.stack([fu, fv], axis=-1)
    safe &= np.isfinite(residual).all(axis=-1)
    values = np.linalg.norm(residual[safe], axis=-1)
    return dict(
        support_count=int(safe.sum()),
        median_px=float(np.median(values)) if len(values) else np.nan,
        p90_px=float(np.percentile(values, 90)) if len(values) else np.nan,
        p95_px=float(np.percentile(values, 95)) if len(values) else np.nan,
        fraction_gt_0p5_px=float(np.mean(values > 0.5)) if len(values) else np.nan,
        fraction_gt_1_px=float(np.mean(values > 1)) if len(values) else np.nan,
        maximum_px=float(np.max(values)) if len(values) else np.nan,
        support=safe,
        residual_map=residual,
    )
