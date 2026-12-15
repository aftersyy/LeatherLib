"""Build independent ScienceDB specimen archives from a LeatherLib 4 package.

Run from the repository root with python -m processing.build_release --help.
"""

import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import defaultdict
from itertools import product
from pathlib import Path, PurePosixPath

from .convert import check, digest, key, readcsv, readjson, scan_h5, trial_h5

BASE = Path(__file__).resolve().parents[1]
TEMPLATES = BASE / "publication"
SCHEMA = "1.0"
SOURCE_MANIFEST = "c1a752dc43a8c43364c07d7891c9ab87bc36eaae5ba0f96099304f3e9f77532b"


def hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jsonbytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def csvbytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def paths(sid):
    stem = f"data/{sid}/Static/{sid}"
    return dict(
        rgb_path=stem + "_rgb.bmp",
        scan_01_path=stem + "_scan_01.h5",
        scan_02_path=stem + "_scan_02.h5",
    )


def trial_row(r):
    s, c, t = r["specimen_id"], r["condition_code"], int(r["repeat_index"])
    stem = f"data/{s}/Dynamic/{c}/" + key(r)
    return dict(
        specimen_id=s,
        condition_code=c,
        repeat_index=t,
        h5_path=stem + ".h5",
        video_path=stem + ".mp4",
        **{n: int(r[n]) for n in ("image_frames", "force_rows", "motion_rows")},
    )


def catalog_files(specimens, trials, conditions):
    ids = [f"Leather_{i:03}" for i in range(1, 101)]
    check([s["specimen_id"] for s in specimens] == ids, "specimen IDs")
    check(len(conditions) == 15 and len(trials) == 4500, "catalog size")
    check(
        {(r["specimen_id"], r["condition_code"], int(r["repeat_index"])) for r in trials}
        == set(product(ids, conditions, range(1, 4))),
        "unique keys",
    )
    check(
        len(
            {
                v.casefold()
                for row in specimens + trials
                for k, v in row.items()
                if k.endswith("_path")
            }
        )
        == 9300,
        "file names",
    )
    info = dict(
        title="LeatherLib: Multimodal surface and tactile measurements of 100 leather specimens",
        schema_version=SCHEMA,
        data_license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        specimen_count=len(specimens),
        condition_count=len(conditions),
        recording_count=len(trials),
        rgb_count=len(specimens),
        scan_count=2 * len(specimens),
        repeats_per_condition=3,
        trial_key=["specimen_id", "condition_code", "repeat_index"],
        totals={
            k: sum(int(r[k]) for r in trials) for k in ("image_frames", "motion_rows", "force_rows")
        },
    )
    files = {
        "dataset.json": jsonbytes(info),
        "specimens.csv": csvbytes(specimens),
        "conditions.json": jsonbytes(conditions),
        "trials.csv": csvbytes(trials),
    }
    for p in ["README.md", "FORMAT.md", "LICENSE.txt", "read_example.py"]:
        files[p] = (TEMPLATES / p).read_bytes()
    return files


def catalogs(root):
    d = root / "metadata"
    specimens = []
    measure = {r["specimen_id"]: r for r in readcsv(d / "physical_measurements.csv")}
    for s in sorted(readcsv(d / "specimen_metadata.csv"), key=lambda x: x["specimen_id"]):
        sid = s["specimen_id"]
        record = {
            k: s[k]
            for k in ("specimen_id", "material_name_en", "micro_grain_class", "macro_relief_class")
        }
        record.update(
            {f"shore_a_{i:02}": float(measure[sid][f"reading_{i:02}"]) for i in range(1, 8)}
        )
        specimens.append({**record, **paths(sid)})
    conditions = {
        c["condition_code"]: dict(interaction_type=c["interaction_type"], steps=[])
        for c in readcsv(d / "conditions.csv")
    }
    for r in sorted(readcsv(d / "condition_phases.csv"), key=lambda r: int(r["phase_order"])):
        steps = conditions[r["condition_code"]]["steps"]
        check(int(r["phase_order"]) == len(steps) + 1, "protocol order")
        step = {}
        for k, v in r.items():
            if (
                not v
                or k in ("condition_code", "phase_order")
                or (k == "reciprocating" and r["action"] != "lateral_sliding")
            ):
                continue
            step[k] = v if k in ("action", "direction") else json.loads(v)
        steps.append(step)
    order = {k: i for i, k in enumerate(conditions)}
    source = sorted(
        readcsv(d / "interaction_index.csv"),
        key=lambda r: (r["specimen_id"], order[r["condition_code"]], int(r["repeat_index"])),
    )
    trials = [trial_row(r) for r in source]
    return catalog_files(specimens, trials, conditions), source


def info(name):
    path = PurePosixPath(name)
    check(
        not path.is_absolute() and ".." not in path.parts and "\\" not in name and ":" not in name,
        name,
    )
    entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    return entry


def manifest(digests):
    return "".join(f"{v}  {k}\n" for k, v in sorted(digests.items())).encode("utf-8")


def write_catalog(path, files):
    temp = path.with_suffix(".zip.partial")
    with zipfile.ZipFile(temp, "w", allowZip64=True) as z:
        for k, v in files.items():
            z.writestr(info(k), v)
        z.writestr(info("catalog.sha256"), manifest({k: digest(v) for k, v in files.items()}))
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None, "catalog CRC")
    if path.exists():
        check(hash_file(temp) == hash_file(path), "Catalog changed. Use a clean destination.")
        temp.unlink()
    else:
        temp.replace(path)


def read_checked(root, path, sums):
    check(
        path in sums
        and ".." not in PurePosixPath(path).parts
        and not PurePosixPath(path).is_absolute(),
        path,
    )
    payload = (root / path).read_bytes()
    check(digest(payload) == sums[path], "Source mismatch: " + path)
    return payload


def package_one(root, sid, rows, assets, path, sums):
    check(len(rows) == 45 and len(assets) == 5, sid)
    staged = path.with_suffix(".zip.partial")
    static = paths(sid)
    source = {(r["observation_id"], r["asset_type"]): r["file_path"] for r in assets}

    def load(p):
        return read_checked(root, p, sums)

    hashes = {}

    def add(z, k, data):
        check(k not in hashes, k)
        z.writestr(info(k), data)
        hashes[k] = digest(data)

    with zipfile.ZipFile(staged, "w", allowZip64=True) as z:
        rgb = next(v for (_, kind), v in source.items() if kind == "rgb_image")
        add(z, static["rgb_path"], load(rgb))
        for i in (1, 2):
            obs = f"{sid}_scan_{i:02}"
            out = scan_h5(
                load(source[obs, "profile_scan_h5"]), load(source[obs, "point_cloud_npz"]), sid, i
            )
            add(z, static[f"scan_{i:02}_path"], out)
            del out
        for n, r in enumerate(rows, 1):
            q = trial_row(r)
            transformed = trial_h5(
                load(r["h5_path"]),
                load(r["frames_jsonl_path"]),
                json.loads(load(r["alignment_report_path"])),
                r,
            )
            add(z, q["h5_path"], transformed)
            add(z, q["video_path"], load(r["video_path"]))
            if n % 9 == 0:
                print(sid, n, "of 45", flush=True)
        check(len(hashes) == 93, "part size")
        z.writestr(info(f"checksums/{sid}.sha256"), manifest(hashes))
    with zipfile.ZipFile(staged) as z:
        check(len(z.infolist()) == 94, "ZIP directory")
        for k, v in hashes.items():
            with z.open(k) as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == v, k)
    staged.replace(path)


def select(spec):
    values = set()
    for term in spec.split(","):
        ends = term.split("-")
        check(len(ends) <= 2 and 1 <= int(ends[0]) <= int(ends[-1]) <= 100, term)
        values.update(range(int(ends[0]), int(ends[-1]) + 1))
    return [f"Leather_{i:03}" for i in sorted(values)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="Output folder for uploadable ZIP files"
    )
    parser.add_argument("--ids", default="1-100", help="Specimen numbers such as 1,3-7 or 1-100")
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--reserve-gib", type=float, default=5)
    args = parser.parse_args()
    root = args.source.resolve()
    out = args.output.resolve()
    check(
        not out.is_relative_to(root)
        and not root.is_relative_to(out)
        and not out.is_relative_to(BASE),
        "Keep destination outside the input data and code",
    )
    check(
        hash_file(root / "checksums.sha256") == SOURCE_MANIFEST,
        "Expected the frozen LeatherLib 4 source manifest",
    )
    sums = {
        name: k
        for k, name in (
            line.split("  ", 1)
            for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines()
            if line
        )
    }
    for p in (
        "interaction_index",
        "static_data_index",
        "specimen_metadata",
        "physical_measurements",
        "conditions",
        "condition_phases",
    ):
        read_checked(root, "metadata/" + p + ".csv", sums)
    out.mkdir(parents=True, exist_ok=True)
    receipts = out.parent / (out.name + "_verification")
    receipts.mkdir(exist_ok=True)
    files, rows = catalogs(root)
    parts = defaultdict(list)
    assets = defaultdict(list)
    for r in rows:
        parts[r["specimen_id"]].append(r)
    for a in readcsv(root / "metadata/static_data_index.csv"):
        assets[a["specimen_id"]].append(a)
    cat = out / "LeatherLib_catalog.zip"
    write_catalog(cat, files)
    print("Catalog:", cat, flush=True)
    if args.catalog_only:
        return

    def receipt(sid):
        return receipts / (sid + ".json")

    for sid in select(args.ids):
        path = out / (sid + ".zip")
        log = receipt(sid)
        if path.exists():
            check(
                log.exists() and readjson(log)["sha256"] == hash_file(path),
                f"Check unverified existing file {path}. No overwrite performed.",
            )
            print(sid, "already verified", flush=True)
            continue
        free = shutil.disk_usage(out).free
        check(
            free >= (max(args.reserve_gib, 0) + 3) * 2**30,
            "Low disk space. Resume in the same location after freeing space.",
        )
        print("Building", sid, flush=True)
        package_one(root, sid, parts[sid], assets[sid], path, sums)
        log.write_bytes(
            jsonbytes(
                dict(
                    name=path.name, sha256=hash_file(path), bytes=path.stat().st_size, recordings=45
                )
            )
        )
        print("Verified", path.name, path.stat().st_size, flush=True)
    verified = {cat.name: hash_file(cat)}
    for sid in parts:
        if (out / (sid + ".zip")).exists() and receipt(sid).exists():
            obj = readjson(receipt(sid))
            verified[obj["name"]] = obj["sha256"]
    if len(verified) == 101:
        (out / "checksums.sha256").write_bytes(manifest(verified))
        print(
            "Complete. 100 specimen ZIPs and one catalog. Run the independent verifier before uploading."
        )
    else:
        print("Partial release:", len(verified) - 1, "of 100 specimen ZIPs in this folder.")


if __name__ == "__main__":
    main()
