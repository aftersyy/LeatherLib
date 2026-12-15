"""Compare regenerated frame indices, QA, reference choices and optical q to frozen evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.output_dir
    raw = json.loads((out / "loading_sites.json").read_text(encoding="utf8"))
    reference = json.loads(
        (HERE.parent / "reference/loading_sites.json").read_text(encoding="utf8")
    )
    lookup = {(r["record_id"], r["site_index"]): r for r in reference}
    count = 0
    max_q = 0.0
    for r in raw:
        old = lookup[(r["record_id"], r["site_index"])]
        for key in [
            "eligible_at_50pct",
            "eligible_at_80pct",
            "reference_indices",
            "calibration_indices",
            "noise_indices",
            "background_pass",
            "reference_tier",
        ]:
            assert r.get(key) == old.get(key), (r["record_id"], r["site_index"], key)
        a = r.get("frames", [])
        b = old.get("frames", [])
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert (x["video_index"], x["pass_qa"]) == (y["video_index"], y["pass_qa"])
            for k in ["time_s", "displacement", "force", "fb", "boundary", "q"]:
                if x[k] is None or y[k] is None:
                    assert x[k] is y[k]
                else:
                    np.testing.assert_allclose(
                        x[k], y[k], atol=1e-6, rtol=0, err_msg=f"{r['record_id']} {k}"
                    )
            if x["q"] is not None:
                max_q = max(max_q, abs(x["q"] - y["q"]))
            count += 1
    report = dict(
        passed=True,
        records=len({r["record_id"] for r in raw}),
        sites=len(raw),
        frames=count,
        max_q_abs_difference=max_q,
        tolerance=1e-6,
        scope="Fresh source-video decode and vendor-backed response calculation; no hardware access",
    )
    (out / "response_validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
