"""Reproduce the 50 reported 60-training/15-test splits with nested model selection."""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed

import models as b
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
FAMS = ["KNN", "SVM", "RF", "GB", "MLP"]
FEATURES = b.FEATURES


def data(path):
    return pd.read_csv(
        path, dtype={"specimen_id": str, "specimen_group_id": str}, float_precision="round_trip"
    )


def job(s):
    d = data(s["_features"]).set_index("specimen_id")
    train = d.loc[s["train_specimen_ids"]]
    test = d.loc[s["test_specimen_ids"]]
    assert not set(train.specimen_group_id) & set(test.specimen_group_id)
    y = train.hardness_class_code.to_numpy()
    yt = test.hardness_class_code.to_numpy()
    inner = list(
        StratifiedKFold(3, shuffle=True, random_state=20261208).split(np.zeros((len(y), 1)), y)
    )
    models = []
    candidates = []
    predictions = []
    warns = []
    for feature, columns in FEATURES.items():
        x = train[columns].to_numpy()
        xt = test[columns].to_numpy()
        for family in FAMS:
            best = None
            for ci, params in enumerate(b.GRIDS[family]):
                pred = np.empty(len(y), int)
                for fold, (a, z) in enumerate(inner):
                    assert not set(train.iloc[a].specimen_group_id) & set(
                        train.iloc[z].specimen_group_id
                    )
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model = b.model(family, params).fit(x[a], y[a])
                        pred[z] = model.predict(x[z])
                    warns.extend(
                        dict(
                            feature=feature,
                            family=family,
                            candidate=ci,
                            inner=fold,
                            message=str(w.message),
                        )
                        for w in caught
                    )
                score = b.score(y, pred)
                candidates.append(dict(feature=feature, family=family, candidate=ci, **score))
                if best is None or b.rank(score) > b.rank(best[1]):
                    best = (ci, score)
            ci, cv = best
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = b.model(family, b.GRIDS[family][ci]).fit(x, y)
                p = model.predict(xt)
            warns.extend(
                dict(feature=feature, family=family, candidate=ci, inner=-1, message=str(w.message))
                for w in caught
            )
            models.append(
                dict(
                    feature=feature,
                    family=family,
                    selected_candidate=ci,
                    cv_accuracy=cv["accuracy"],
                    cv_balanced_accuracy=cv["balanced_accuracy"],
                    cv_macro_f1=cv["macro_f1"],
                    **b.score(yt, p),
                )
            )
            predictions.extend(
                dict(
                    feature=feature,
                    family=family,
                    specimen_id=specimen_id,
                    truth=int(t),
                    prediction=int(q),
                )
                for specimen_id, t, q in zip(test.index, yt, p)
            )
    result = dict(
        split=s,
        models=models,
        candidates=candidates,
        predictions=predictions,
        warnings=warns,
        inner_splits=[
            dict(
                inner=i,
                train_specimen_ids=train.index[a].tolist(),
                validation_specimen_ids=train.index[z].tolist(),
            )
            for i, (a, z) in enumerate(inner)
        ],
    )
    (Path(s["_output"]) / "jobs").mkdir(parents=True, exist_ok=True)
    (Path(s["_output"]) / "jobs" / f"{s['split_id']}.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf8"
    )
    return s["split_id"], max(r["accuracy"] for r in models), len(warns)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--split", type=int, action="append", help="1-based displayed split; omit for all 50"
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--features-file",
        type=Path,
        default=ROOT / "reference/inputs.csv",
        help="Use freshly regenerated inputs.csv, or the frozen reference by default",
    )
    args = ap.parse_args()
    out = args.output_dir.resolve()
    if out.is_relative_to(ROOT.parents[1]):
        raise ValueError("Choose an output directory outside the release")
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads((ROOT / "reference/splits.json").read_text(encoding="utf8"))
    if args.split:
        splits = [s for s in splits if s["repeat"] + 1 in args.split]
    if not splits:
        raise ValueError("No valid split selected")
    for s in splits:
        s["_output"] = str(out)
        s["_features"] = str(args.features_file.resolve())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(job, s) for s in splits]
        for i, f in enumerate(as_completed(pending), 1):
            print(i, len(splits), f.result(), flush=True)
    rows = {k: [] for k in ["models", "candidates", "predictions", "warnings"]}
    for s in splits:
        z = json.loads((out / "jobs" / f"{s['split_id']}.json").read_text(encoding="utf8"))
        meta = {
            k: s[k]
            for k in ["split_id", "strategy", "train_per_class", "repeat", "train_n", "test_n"]
        }
        for k in rows:
            rows[k].extend(dict(**meta, **r) for r in z[k])
    for k, v in rows.items():
        frame = pd.DataFrame(v)
        if k == "warnings" and not len(frame):
            frame = pd.DataFrame(
                columns=[
                    "split_id",
                    "strategy",
                    "train_per_class",
                    "repeat",
                    "train_n",
                    "test_n",
                    "feature",
                    "family",
                    "candidate",
                    "inner",
                    "message",
                ]
            )
        frame.to_csv(out / f"{k}.csv", index=False)
    m = pd.DataFrame(rows["models"])
    m.groupby(["family", "feature"])[["accuracy", "balanced_accuracy", "macro_f1"]].agg(
        ["mean", "std", "min", "max", "count"]
    ).to_csv(out / "summary.csv")
    # Compare selected candidates, all nested-CV scores and per-specimen predictions.
    checks = {}
    differences = {}
    for name, keys, values in [
        (
            "models",
            ["split_id", "feature", "family"],
            [
                "selected_candidate",
                "cv_accuracy",
                "cv_balanced_accuracy",
                "cv_macro_f1",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
            ],
        ),
        (
            "candidates",
            ["split_id", "feature", "family", "candidate"],
            ["accuracy", "balanced_accuracy", "macro_f1"],
        ),
        ("predictions", ["split_id", "feature", "family", "specimen_id"], ["truth", "prediction"]),
    ]:
        ref = pd.read_csv(
            ROOT / "reference" / f"{name}.csv",
            dtype={"specimen_id": str},
            float_precision="round_trip",
        ).set_index(keys)
        actual = pd.DataFrame(rows[name]).set_index(keys)
        ref = ref.loc[actual.index]
        changed = ~np.isclose(
            actual[values].to_numpy(float),
            ref[values].to_numpy(float),
            atol=1e-12,
            rtol=0,
            equal_nan=True,
        ).all(axis=1)
        differences[name] = int(changed.sum())
        if changed.any():
            diff = ref.loc[changed, values].join(
                actual.loc[changed, values], lsuffix="_reference", rsuffix="_observed"
            )
            diff.to_csv(out / (name + "_differences.csv"))
        elif (out / (name + "_differences.csv")).exists():
            (out / (name + "_differences.csv")).unlink()
        checks[name] = len(actual)
    passed = not any(differences.values())
    report = dict(
        passed=passed,
        checks=checks,
        different_rows=differences,
        scope="Nested cross-validation, model selection and held-out predictions",
        atol=1e-12,
    )
    (out / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise SystemExit(
            "Differences from stored results. See validation.json and *_differences.csv in the output folder."
        )


if __name__ == "__main__":
    main()
