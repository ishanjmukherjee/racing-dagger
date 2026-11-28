# racing-dagger

How many behavior-cloning labels match DAgger on a top-down 2D racing task, and how that exchange rate changes with label budget, horizon, dynamics noise, sensors and model size.

## Tracks

`data/tracks/{train,test}.npz` hold 1000 training and 200 test tracks. Each file stores only spline control points and the generator config, and `load_split` rebuilds the full geometry from them. `data/tracks/summary.json` records the config and per-split statistics.

```bash
uv run python -m racing_dagger.tracks                     # regenerate the splits
uv run python -m racing_dagger.viz data/tracks/train.npz --out outputs/tracks_train.png
uv run pytest
```

## Car

`racing_dagger.car` is a batched PyTorch kinematic bicycle that drives at a constant 10 m/s and is steered by a normalized command in [-1, 1]. Each step moves the car along an exact arc. Steering is rate-limited, and optional AR(1) steering noise (`steer_noise`, `noise_corr`) sets how much the car drifts off its intended path. With the defaults, the tightest turn the car can make is 4.6 m in radius, below the tracks' 6 m minimum.

```bash
uv run python -m racing_dagger.car --out outputs/car_demo.png   # steering arcs and noise drift
```

## Track position and crashes

`racing_dagger.tracking.Tracker` follows each car along its track. For each car it reports:
- `s`: arc length along the centerline,
- `lateral`: signed offset from the centerline, positive to the left,
- `heading_error`: angle between the car and the centerline,
- `progress`: distance driven along the centerline, which keeps counting past the start line, so laps are `progress / length`,
- `off_track`: whether `|lateral|` exceeds half the track width.

Each step searches only a small window of centerline points around the car's previous position. `TrackTensors` holds a track split as padded tensors.

```bash
uv run python -m racing_dagger.tracking --out outputs/tracking_demo.png   # crash points under constant steering
```

## Ray sensors

`racing_dagger.sensors.RaySensor` gives the learner its observation: a fan of rays from the car, each reading the distance to the first track edge it hits. The defaults are 9 rays spread over 180° (-90° to +90° around the heading) with a 30 m range, and a ray that sees no edge reads exactly 30. `read(track_id, index, pos, heading)` returns a `(B, n_rays)` tensor in meters, ordered right to left. It takes `index` from the tracker and checks only edge segments within ray range of the car.

```bash
uv run python -m racing_dagger.sensors --out outputs/sensors_demo.png   # rays and readings for three cars
```

## Expert

`racing_dagger.expert.PurePursuitExpert` is the scripted expert. Each step it takes the point 6 m ahead of the car along the true centerline and steers onto the circle that leaves the car along its heading and passes through that point. `act(position, car)` takes the tracker's `TrackPosition` and the `CarState` and returns commands in [-1, 1]. The expert never reads the ray sensors. `run_laps` drives cars with the expert from the start line and reports crashes, laps and sideways offsets.

The calibration tool sweeps lookahead and steering noise and reports the crash-free lap rate:

```bash
uv run python -m racing_dagger.expert --out outputs/expert_calibration   # results.json and calibration.png
```
