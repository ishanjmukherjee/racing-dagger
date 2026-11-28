# Notes for agents

## Research directions

- Minimum turn radius (`TrackConfig.min_radius` in `src/racing_dagger/tracks.py`) is a parameter of interest for the BC vs. DAgger label exchange rate. Tighter turns leave less margin for error, so mistakes may compound faster and widen the gap between the two methods. Expect to sweep it alongside horizon, dynamics noise, sensors and model size. The committed splits use 6 m.
- Steering noise (`CarConfig.steer_noise` and `CarConfig.noise_corr` in `src/racing_dagger/car.py`) is another parameter of interest. We want the exchange rate as a function of noise. Noisy expert rollouts drift off the centerline and record the expert recovering, which may give BC some of what DAgger provides and shrink the gap. Sweep the noise size, and treat its correlation as a second axis, since at equal size correlated noise causes much more drift. Calibrate the range so the expert still completes laps reliably at the highest setting.
