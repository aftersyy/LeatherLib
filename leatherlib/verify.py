"""Verify a directory scaffold, extracted data, or the complete ScienceDB upload folder."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from itertools import product
from pathlib import Path

from .io import Dataset


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(f):
    return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(text):
    pairs = [line.split("  ", 1) for line in text.splitlines() if line.strip()]
    hashes = {p[1]: p[0] for p in pairs}
    require(len(hashes) == len(pairs), "Duplicate manifest paths")
    return hashes


def verify_catalog(items, conditions, records, info):
    ids = {f"Leather_{i:03}" for i in range(1, 101)}
    codes = {"P01", "P02", "T01", "T02", "L1", "L2", "L3"} | {f"S0{i}" for i in range(1, 9)}
    require(
        len(items) == 100 and {r["specimen_id"] for r in items} == ids, "Expected 100 specimens"
    )
    require(set(conditions) == codes, "Unexpected protocol catalog")
    for name, condition in conditions.items():
        require(len(condition["steps"]) == (3 if name.startswith("L") else 1), name)
    require(
        len(records) == 4500
        and {(r["specimen_id"], r["condition_code"], int(r["repeat_index"])) for r in records}
        == set(product(ids, codes, [1, 2, 3])),
        "Invalid trial keys",
    )
    paths = {sid: set() for sid in ids}
    for s in items:
        sid = s["specimen_id"]
        for col, end in [
            ("rgb_path", "rgb.bmp"),
            ("scan_01_path", "scan_01.h5"),
            ("scan_02_path", "scan_02.h5"),
        ]:
            require(s[col] == f"data/{sid}/Static/{sid}_{end}", s[col])
            paths[sid].add(s[col])
        require(
            all(0 <= float(s[f"shore_a_{i:02}"]) <= 100 for i in range(1, 8)), sid + " hardness"
        )
    for r in records:
        sid, c = r["specimen_id"], r["condition_code"]
        stem = f"data/{sid}/Dynamic/{c}/{sid}_{c}_r{int(r['repeat_index']):02}"
        for col, suffix in [("h5_path", ".h5"), ("video_path", ".mp4")]:
            require(r[col] == stem + suffix, r[col])
            paths[sid].add(r[col])
    require(all(len(values) == 93 for values in paths.values()), "Each specimen has 93 files")
    require(info["data_license"] == "CC-BY-4.0", "license")
    for k in ("image_frames", "force_rows", "motion_rows"):
        require(
            all(int(r[k]) > 0 for r in records)
            and sum(int(r[k]) for r in records) == info["totals"][k],
            k,
        )
    return paths


def check_directory(root, mode):
    ds = Dataset(root)
    paths = verify_catalog(
        list(ds.specimens.values()),
        ds.conditions,
        list(ds.trials.values()),
        json.loads((root / "dataset.json").read_text(encoding="utf8")),
    )
    simple = manifest((root / "catalog.sha256").read_text(encoding="utf8"))
    for name, expected in simple.items():
        with ds.path({"file": name}, "file").open("rb") as stream:
            require(sha256(stream) == expected, name)
    expected = set().union(*paths.values())
    if mode == "scaffold":
        dirs = {p.parent for p in map(Path, expected)}
        for p in dirs:
            require((root / p).is_dir(), str(p))
        extra = [
            p
            for p in (root / "data").rglob("*")
            if (not p.is_dir() or p.is_symlink()) and p.name not in [".DS_Store", "Thumbs.db"]
        ]
        require(not extra, f"Scaffold contains payload or placeholders: {extra[:4]}")
    else:
        for sid, names in sorted(paths.items()):
            sums = manifest((root / "checksums" / (sid + ".sha256")).read_text(encoding="utf-8"))
            require(names == sums.keys(), sid)
            for name in names:
                with ds.path({"file": name}, "file").open("rb") as f:
                    require(sha256(f) == sums[name], name)
    return dict(
        mode=mode,
        specimens=100,
        conditions=15,
        steps=21,
        unique_recordings=4500,
        expected_payload_files=len(expected),
        verified_payload_files=0 if mode == "scaffold" else len(expected),
    )


def check_package(root):
    checks = manifest((root / "checksums.sha256").read_text(encoding="utf-8"))
    catalog = "LeatherLib_catalog.zip"
    with zipfile.ZipFile(root / catalog) as z:
        entries = manifest(z.read("catalog.sha256").decode())
        require(len(z.namelist()) == len(entries) + 1, "catalog ZIP entries")
        for name, value in entries.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == value, name)

        def rows(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode())))

        paths = verify_catalog(
            rows("specimens.csv"),
            json.loads(z.read("conditions.json")),
            rows("trials.csv"),
            json.loads(z.read("dataset.json")),
        )
    require(set(checks) == {s + ".zip" for s in paths} | {catalog}, "Expected 101 archives")
    require(
        {p.name for p in root.iterdir() if not p.name.startswith(".")}
        == set(checks) | {"checksums.sha256"},
        "Unexpected files or directories in upload folder",
    )
    for name in sorted(checks):
        with (root / name).open("rb") as stream:
            require(sha256(stream) == checks[name], name)
        if name == catalog:
            continue
        sid = Path(name).stem
        with zipfile.ZipFile(root / name) as z:
            sums = manifest(z.read(f"checksums/{sid}.sha256").decode())
            require(len(z.namelist()) == 94 and set(sums) == paths[sid], sid)
            for rel, value in sums.items():
                with z.open(rel) as member:
                    require(sha256(member) == value, rel)
        print("Verified", sid, flush=True)
    return dict(mode="archives", archives=len(checks), verified_payload_files=9300)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["scaffold", "extracted", "archives"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    if a.mode == "archives":
        result = check_package(a.root)
    else:
        result = check_directory(a.root, a.mode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
