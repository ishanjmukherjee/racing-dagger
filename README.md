# racing_dagger

How many behavior-cloning labels match DAgger on a top-down 2D racing task, and how that exchange rate changes with label budget, horizon, dynamics noise, sensors and model size.

## Tracks

`data/tracks/{train,test}.npz` hold 1000 training and 200 test tracks. Each file stores only spline control points and the generator config, and `load_split` rebuilds the full geometry from them. `data/tracks/summary.json` records the config and per-split statistics.

```bash
uv run python -m racing_dagger.tracks                     # regenerate the splits
uv run python -m racing_dagger.viz data/tracks/train.npz --out outputs/tracks_train.png
uv run pytest
```
