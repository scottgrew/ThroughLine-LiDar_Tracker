# Throughline

A C++ lidar tracker for the Waymo Open Dataset. The input is a detector's 3D boxes for cars, pedestrians and cyclists. The output is a track for each object: one ID across scans, a speed, and a predicted path for the next 3 seconds.

![Tracking on Waymo lidar](docs/media/street.gif)

## Results

MOTA on 152 Waymo validation scenes that were not used for tuning, with CasA's published detections, measured with Waymo's evaluator. MOTA is 1 minus the rate of missed objects, false objects and ID swaps.

| cars | pedestrians | cyclists |
|---|---|---|
| 0.594 | 0.623 | 0.605 |

## Method

Position and speed are estimated with one Kalman filter per track. In every scan, boxes are matched to the closest predicted track of the same class, high-scoring boxes first. Low-scoring boxes are only used to continue existing tracks. Tracks without a box in the current scan are not reported, and are deleted after five scans in a row without one.

## Build

Ubuntu 26.04 with `clang`, `clang-format`, `clang-tidy`, `cmake`, `ninja-build`, `protobuf-compiler`, `libprotobuf-dev`, `libzstd-dev`, `liblz4-dev` and [uv](https://docs.astral.sh/uv/).

```
make setup
make build
make test
```

## Run

The Waymo v2 files go in `data/parquet/`, and CasA's `result.pkl` from [3D-Multi-Object-Tracker](https://github.com/hailanyi/3D-Multi-Object-Tracker) in `data/casa/data/waymo/detections/val/`. `SEGMENT=<name>` selects the scene.

```
make live       # Lichtblick, ws://127.0.0.1:8765
make record     # live, and writes out/demo.mcap
make run        # writes out/tracks.csv
make official   # scores out/tracks.csv, needs Docker
```
