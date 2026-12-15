"""Compare regenerated scientific metrics against the frozen 100-specimen analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    out = args.output_dir
    checked = {}
    for name, keys in [
        ("record_stage_windows", ["record_id", "stage"]),
        ("condition_repeatability", ["material_id", "source_protocol_ordinal"]),
        ("motion_stage_repeatability", ["material_id", "source_protocol_ordinal", "stage"]),
        ("force_stage_repeatability", ["material_id", "source_protocol_ordinal", "stage"]),
        ("record_coverage", ["record_id"]),
    ]:
        a = pd.read_csv(out / "results" / f"{name}.csv", float_precision="round_trip").set_index(
            keys
        )
        b = (
            pd.read_csv(HERE / "reference" / f"{name}.csv", float_precision="round_trip")
            .set_index(keys)
            .loc[a.index]
        )
        if not a.index.is_unique or a.empty:
            raise ValueError("Each computed row must have a distinct key")
        numeric = [c for c in a.select_dtypes(include="number") if c in b and c not in keys]
        np.testing.assert_allclose(
            a[numeric].to_numpy(float),
            b[numeric].to_numpy(float),
            atol=1e-9,
            rtol=1e-10,
            equal_nan=True,
            err_msg=name,
        )
        for c in [
            "evaluated",
            "found",
            "reason",
            "upstream_reason",
            "phase_source",
            "common_stage",
            "fixed_first_stage",
            "all_stages",
            "chosen_stage",
            "any_found",
        ]:
            if c in a and c in b:
                assert (
                    a[c].astype("string").fillna("") == b[c].astype("string").fillna("")
                ).all(), (name, c)
        checked[name] = dict(rows=len(a), numeric_columns=len(numeric))
    summary_fields = 0
    if checked["condition_repeatability"]["rows"] == 1500:
        actual = json.loads((out / "results/summary.json").read_text(encoding="utf8"))
        expected = json.loads((HERE / "reference/summary.json").read_text(encoding="utf8"))

        def compare(a, b, path=""):
            nonlocal summary_fields
            if isinstance(b, dict):
                for k, v in b.items():
                    if k not in ["material_name", "condition_folder"]:
                        compare(a[k], v, path + "/" + k)
            elif isinstance(b, list):
                assert len(a) == len(b), path
                for i, (x, y) in enumerate(zip(a, b)):
                    compare(x, y, path + "/" + str(i))
            elif isinstance(b, (int, float)):
                np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-10, err_msg=path)
                summary_fields += 1
            else:
                assert a == b, (path, a, b)

        compare(actual, expected)
    report = dict(
        passed=True,
        checks=checked,
        summary_numeric_fields=summary_fields,
        numeric_atol=1e-9,
        numeric_rtol=1e-10,
    )
    (out / "reproduction_validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
