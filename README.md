# Throughline

C++ multi-object tracker for Waymo Open Dataset lidar. It tracks the cars, pedestrians and cyclists in CasA's 3D detections, keeps each object's ID through missed detections, predicts each track 3 s ahead, and streams the scene to Lichtblick.

![Tracking on Waymo lidar](docs/media/turn.gif)

## Results

MOTA from Waymo's evaluator (LEVEL_2) on CasA's published detections, measured with the earlier extended Kalman filter; not yet re-scored with the current filter:

| scene | cars | pedestrians |
|---|---|---|
| fast road, 63 km/h | 0.30 | 0.23 |
| junction at walking pace | 0.54 | 0.57 |
| slow turn, 21 km/h | 0.71 | 0.34 |

A frame takes 3 to 5 ms at the median and under 12 ms at the 99th percentile across the three scenes; scans arrive every 100 ms.

## Method

### Motion model

Each track runs a Kalman filter on a constant-velocity model: position and speed along x and y. One setting for every class gives a new track's speed uncertainty (10 m/s) and the acceleration noise (3 m/s²), and the detector's position error is a chosen 0.3 m, not measured from the clip's labels. Each track's heading is its last matched box's. Code: `src/filter`.

### Association

Each frame, detections are matched to the predicted tracks closest pair first on Mahalanobis distance, gated at χ² = 9.21 (99% for position). A track is confirmed after 3 hits and deleted after 5 misses. Code: `src/tracker`.

### Forecast

Each confirmed track's motion model is run 3 s ahead in 0.1 s steps and drawn as a path.

### Input

`stage/stage_segment.py` reads a Waymo v2 Parquet segment and CasA's detections into an MCAP log of lidar points, vehicle poses and boxes. Detections below a score of 0.5 (vehicles, cyclists) or 0.7 (pedestrians) are dropped.

## Build

Ubuntu 26.04 with `clang`, `clang-format`, `clang-tidy`, `cmake`, `ninja-build`, `protobuf-compiler`, `libprotobuf-dev`, `libzstd-dev`, `liblz4-dev` and [uv](https://docs.astral.sh/uv/); Docker for the evaluator. Data in `data/`: Waymo v2 Parquet and CasA's `result.pkl` from [3D-Multi-Object-Tracker](https://github.com/hailanyi/3D-Multi-Object-Tracker).

```
make setup      # Python packages and C++ libraries
make build
make test       # unit tests
make check      # clang-format, clang-tidy, ruff
```

## Run

```
make stage      # stage a segment and its CasA boxes
make live       # track live; open ws://127.0.0.1:8765 in Lichtblick
make record     # track live and write out/demo.mcap
make run        # track at full speed and write out/tracks.csv
make official   # score out/tracks.csv with Waymo's evaluator
```

`SEGMENT=<name>` picks the segment. `viz/lichtblick_layout.json` is the Lichtblick layout.

## Layout

```
src/     tracker, filter, scene output and log reader
stage/   Waymo and CasA input to MCAP
eval/    Waymo's evaluator in Docker
proto/   message format of the staged log
tests/   unit tests (Catch2)
viz/     Lichtblick layout
```
