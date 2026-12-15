# Preparing a Science Data Bank release

## Scope

The converter reads the LeatherLib 4 source package. It expects `dataset.json`, `metadata/`, `specimens/` and the original SHA-256 manifest, whose fingerprint is pinned in `processing/build_release.py`. Write to a separate directory. It reads the source without modifying it. The output consists of one shared catalog ZIP, 100 independently usable specimen ZIPs and an outer checksum file.

## Build and resume

```shell
python -m processing.build_release --source /path/to/LeatherLib4 --output ../ScienceDB --ids 1
python -m processing.build_release --source /path/to/LeatherLib4 --output ../ScienceDB
python -m leatherlib.verify archives ../ScienceDB
```

A range such as `--ids 2-10,22` builds only the requested parts. `--catalog-only` reads the source tables and produces just the metadata ZIP. Use the same paths to resume. Completed ZIPs are matched against receipts in the adjacent `ScienceDB_verification` folder. A failed build may leave a `.partial` file. Rerunning rebuilds that part. The converter never overwrites a previously completed specimen ZIP without verification. Use one builder per output directory.

Each archive stores 45 HDF5/video pairs, two scan HDF5 files, one photograph and a per-specimen checksum list. The builder verifies hashes of the inputs it consumes, preserves the source bytes of BMP and MP4, compares scan arrays and motion-control values, then reads back every ZIP member before marking that specimen complete. Run the independent verifier on the complete upload directory. Upload only the contents of `ScienceDB/` after successful verification.

## Directory verification

```shell
python -m leatherlib.verify scaffold ../LeatherLib_Dataset
python -m leatherlib.verify extracted ../LeatherLib_Dataset
```

The first mode checks a catalog with empty data folders. The second requires all 9,300 payload files and their checksums. These modes validate different stages. For a partial download, verify the extracted specimen with its `checksums/Leather_NNN.sha256` manifest.

## Data model

The projection keeps the original `step_pos`, `step_target` and `can_pos` matrices and nine other control channels at the native motion rate. Packet timing and shared local clock aliases support refitting. Aggregate statistics, workstation paths, equipment identifiers, internal selection histories and manuscript analysis stay outside the dataset archives. Trial keys use the specimen ID, public condition code and released repeat number.
