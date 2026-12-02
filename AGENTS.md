# Notes for agents

## Research directions

- Minimum turn radius (`TrackConfig.min_radius` in `src/racing_dagger/tracks.py`) is a parameter of interest for the BC vs. DAgger label exchange rate. Tighter turns leave less margin for error, so mistakes may compound faster and widen the gap between the two methods. Expect to sweep it alongside horizon, dynamics noise, sensors and model size. The committed splits use 6 m.
- Steering noise (`CarConfig.steer_noise` in `src/racing_dagger/car.py`) is another parameter of interest. We'd like to vary it and see how the exchange rate depends on it.

## Outputs

- Outputs in `outputs/` (CSVs, PNGs and other results) go with the code that generates them: commit and push them together with that code.
