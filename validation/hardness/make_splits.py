"""Regenerate and verify the actual 50 random-stratified 60/15 specimen splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def make():
    d = pd.read_csv(
        HERE / "reference/inputs.csv",
        dtype={"specimen_id": str, "specimen_group_id": str},
        float_precision="round_trip",
    )
    assert len(d) == d.specimen_id.nunique() == 97 and np.bincount(
        d.hardness_class_code
    ).tolist() == [26, 32, 39]
    output = []
    for repeat in range(50):
        train = []
        test = []
        for c in range(3):
            q = d[d.hardness_class_code == c]
            rng = np.random.default_rng(2026121000 + repeat + c * 10000)
            order = rng.permutation(q.index.to_numpy())
            test.extend(order[:5])
            train.extend(order[5:25])
        s = dict(
            split_id=f"random_all_train20_{repeat:02d}",
            strategy="random_all",
            train_per_class=20,
            repeat=repeat,
            seed=2026121000 + repeat,
            train_n=60,
            test_n=15,
        )
        for role, ids in [("train", train), ("test", test)]:
            s[role + "_specimen_ids"] = d.loc[ids].specimen_id.tolist()
        assert not set(s["train_specimen_ids"]) & set(s["test_specimen_ids"])
        output.append(s)
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.output_dir.resolve()
    if out.is_relative_to(HERE.parents[1]):
        raise ValueError("Choose output outside the release")
    fresh = make()
    reference = json.loads((HERE / "reference/splits.json").read_text(encoding="utf8"))
    assert fresh == reference
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(fresh, indent=2), encoding="utf8")
    print("All 50 seeds and ordered specimen lists reproduce exactly.")


if __name__ == "__main__":
    main()
