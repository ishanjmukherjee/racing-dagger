# racing_dagger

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
