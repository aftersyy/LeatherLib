"""Optional adapter to an independently obtained, fingerprint-matched vendor SDK.
No vendor binaries/source or protected optical kernel is redistributed here.
Only file processing is permitted; hardware/force-network construction is disabled.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


class NativeDepth:
    def __init__(self, sdk_dir):
        sdk_dir = Path(sdk_dir).resolve()
        sys.path.insert(0, str(sdk_dir))
        expected = "16709ba1dd0381727053d0b042f31acb3d1f0779eb22eb49436a8749579a5f0d"
        if (
            hashlib.sha256((sdk_dir / "dmrobotics_f/src/dmSDK.py").read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError("Unverified vendor SDK build")
        manifest = json.loads(
            Path(__file__).with_name("sdk_resources.json").read_text(encoding="utf8")
        )
        for relative, expected_sha in manifest["sha256"].items():
            resource = sdk_dir / relative
            with resource.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected_sha:
                raise ValueError(f"Unverified SDK resource: {relative}")
        import mimetypes

        mimetypes.MimeTypes.read_windows_registry = lambda self, strict=True: None
        from ort_runtime import prepare_force_runtime

        prepare_force_runtime()
        import dmrobotics_f
        import dmrobotics_f.src.dmSDK as sdk

        self.guards = []

        def forbidden(*args, **kwargs):
            self.guards.append("hardware_or_force_network_call")
            raise AssertionError(self.guards[-1])

        for cls in (dmrobotics_f.Sensor, sdk.DMV1, sdk.CameraDeviceManager, sdk.ForceEstimator):
            cls.__init__ = forbidden
        sdk.ForceEstimator.predict = forbidden
        self.sdk = sdk
        self.cfg = dict(np.load(Path(__file__).with_name("sensor_geometry.npz")))
        self.mask = self.cfg["valid_mask"].astype(bool)
        self.points = self.cfg["base_points_map"]
        assert self.mask.shape == (240, 320) and int(self.mask.sum()) == 23849
        serial = os.environ.get("LEATHERLIB_FM_SERIAL")
        if not serial:
            raise RuntimeError("Supply the authorized instrument serial in LEATHERLIB_FM_SERIAL")
        offset = sdk.pyarmor__277(serial)
        self.context = SimpleNamespace(
            pyarmor__296=0,
            pyarmor__250=offset["x_offset"],
            pyarmor__251=offset["y_offset"],
            pyarmor__252=offset["rot_deg"],
            pyarmor__248=320,
            pyarmor__249=240,
        )
        self.roi = tuple(sdk.DMV1._DMV1__compute_processing_roi(self.context, self.mask))
        x0, y0, x1, y1 = self.roi
        self.sl = np.s_[y0:y1, x0:x1]
        self.roi_mask = self.mask[self.sl]
        self.tracker = sdk.FlowTracker(
            backend="cpu", model_path="standard", output_height=y1 - y0, output_width=x1 - x0
        )
        self.normal = self.make_normal()
        cv2.setNumThreads(1)

    def make_normal(self):
        return self.sdk.NormalFromFlowCached(
            backend="cpu",
            sigma_freq=9.0,
            clamp_min=1.0,
            pow_gamma=0.125,
            Z0_map=self.points[self.sl][..., 2].copy(),
        )

    def prepare(self, raw):
        assert raw.shape == (240, 320)
        full = self.sdk.DMV1._DMV1__transform(self.context, raw)
        return np.ascontiguousarray(full[self.sl])

    def depth(self, fullflow, normal=None):
        fullflow = np.asarray(fullflow, np.float32)
        assert fullflow.shape == (240, 320, 2) and np.isfinite(fullflow).all()
        # The ROI and outer mask follow the established OfflineEngine exactly.
        flow = np.ascontiguousarray(fullflow[self.sl]).copy()
        flow[~self.roi_mask] = 0
        local = np.array(
            (normal or self.normal)(flow) / self.sdk.pyarmor__297, np.float32, copy=True
        )
        local[~self.roi_mask] = 0
        depth = np.zeros((240, 320), np.float32)
        depth[self.sl] = local
        depth[~self.mask] = 0
        assert np.isfinite(depth).all()
        return depth

    def verify_geometry(self, data):
        if "valid_mask" in data:
            assert np.array_equal(data["valid_mask"].astype(bool), self.mask)
        if "processing_roi" in data:
            assert tuple(np.asarray(data["processing_roi"]).tolist()) == self.roi
        if "processingROI" in data:
            assert tuple(np.asarray(data["processingROI"]).tolist()) == self.roi

    def independent_check(self, raw, reference_raw, shared_flow, label):
        base = self.prepare(reference_raw)
        self.tracker.setBaseFrame(base)  # Explicit reset on every true frame.
        fresh_local = np.array(self.tracker.t(self.prepare(raw)), np.float32, copy=True)
        fresh_local[~self.roi_mask] = 0
        fresh_flow = np.zeros((240, 320, 2), np.float32)
        fresh_flow[self.sl] = fresh_local
        fresh_flow[~self.mask] = 0
        shared_depth = self.depth(shared_flow)
        fresh_depth = self.depth(fresh_flow, self.make_normal())
        flow_error = float(np.max(np.abs(np.asarray(shared_flow) - fresh_flow)))
        depth_error = float(np.max(np.abs(shared_depth - fresh_depth)))
        result = dict(
            label=label,
            flow_max_abs_error=flow_error,
            depth_max_abs_error=depth_error,
            shared_area_percent=float(np.mean(shared_depth[self.mask] > 0.1) * 100),
            fresh_area_percent=float(np.mean(fresh_depth[self.mask] > 0.1) * 100),
            independent_reference_reset=True,
            fresh_normal_kernel=True,
        )
        assert flow_error <= 1e-5 and depth_error <= 1e-6, result
        return result

    def close(self):
        self.tracker.close()
