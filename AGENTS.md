# Notes for agents

## Research directions

- Minimum turn radius (`TrackConfig.min_radius` in `src/racing_dagger/tracks.py`) is a parameter of interest for the BC vs. DAgger label exchange rate. Tighter turns leave less margin for error, so mistakes may compound faster and widen the gap between the two methods. Expect to sweep it alongside horizon, dynamics noise, sensors and model size. The committed splits use 6 m.
- Steering noise (`CarConfig.steer_noise` in `src/racing_dagger/car.py`) is another parameter of interest. We'd like to vary it and see how the exchange rate depends on it.
- The current wheel angle in the learner's observation (`ObsConfig.steer`) dominates the BC vs. DAgger gap: without collection noise it equals the expert's previous command, and BC learns to copy it. Without it (`--no-steer-obs`), R at 95% crash-free falls from 13-43 (often only a lower bound) to 0.3-4. Sweeps of the other levers should say which observation they use, and may be worth repeating with `--no-steer-obs`.

## Outputs

- Outputs in `outputs/` (CSVs, PNGs and other results) go with the code that generates them: commit and push them together with that code.
- The exception is run directories, `outputs/sweep_*/*_seed*/` (report, checkpoint and per-car results of one training run). There are tens of thousands of files in them, so `main` ignores them and tracks each sweep's `reports.jsonl.gz` (all its `report.json` files) and `outputs/runs.json` (the commit holding its run directories) instead. Don't force-add them.
- `scripts/fetch_runs.py outputs/<sweep>` restores a sweep's run directories; add `--curves` for the older sweeps' `curve.png`. Reports need no fetch: read them with `racing_dagger.runs.load_reports`. Read per-run `.npz` files with `runs.run_files`, or call `runs.require_runs` before loading checkpoints; both fail if a sweep isn't fully on disk instead of silently using part of it.
- After a new sweep, or after adding files to an old one, `scripts/archive_runs.py outputs/<sweep>` commits its run directories to the branch `runs/<sweep>` and updates the tracked files. Push that branch along with the analysis, and never delete or rewrite `runs/*` branches.
- The sweeps up to December 2026 are in commit 715c68f54 of `main`. Rewriting `main`'s history would lose them unless they are archived again first.

## Figures

Figures are sized to be read on a desktop, at the width of a text column (about 740 CSS px on the website, a little more in a GitHub README); on a phone they are zoomed into. Every plotting script calls `racing_dagger.plotstyle.setup()` and saves with `plotstyle.save()`: figures are `plotstyle.WIDTH` (10 in) wide with no text under 13 pt, so the smallest text shows at about 13 px beside 16 px body text. Grids have at most three or four panels per row. `save()` warns about text that would be small on a desktop, overlaps other text or is cut off. `setup()` also pins the font, so figures don't depend on the machine's matplotlibrc.

## Reproducing figures

`scripts/regenerate_figures.sh` rebuilds every committed figure and summary from the sweeps' reports, checkpoints and re-evaluations, first downloading the run directories it needs. It trains nothing.

Committed sweeps, all with 200-step collection rollouts (`--horizon 200`) unless named otherwise:

| Directory | What changes from the default |
|---|---|
| `outputs/sweep_h200` | nothing (noise 0); 25 BC and 5 DAgger seeds |
| `outputs/sweep_h200_noise<n>` | collection steering noise `n` (0.05-0.15 are smaller pilots) |
| `outputs/sweep_h200_nosteer`, `_nosteer_noise0.002` | no wheel angle in the observation; 10 BC and 10 DAgger seeds, with one- and four-lap re-drives |
| `outputs/sweep_h200_steerjitter<j>` | Gaussian noise `j` added to the wheel-angle input during training only (BC) |
| `outputs/sweep_h200_jitter<j>` | Gaussian noise `j` added to every input during training only (BC) |
| `outputs/sweep_h200_starts` | collection starts up to 0.3 m and 0.1 rad off the centerline (BC) |
| `outputs/sweep_bc_dagger`, `sweep_drivesel`, `sweep_width`, `sweep_radius`, `sweep_rw` | earlier sweeps with 50-step rollouts or other recipes |

Analysis scripts beyond `analyze_sweep.py`:

- `scripts/noise_summary.py`: R against collection noise for every width and level.
- `scripts/performance_grid.py`: crash-free rate against labels, one row per collection noise level and one column per width, optionally with 10th-90th percentile bands across seeds.
- `scripts/isotonic_grid.py`: the isotonic fit the exchange rate is read from against the raw mean crash-free rate, in the same grid.
- `scripts/reeval_disagreement.py`: re-drives saved policies (fetch their run directories first) with the expert labelling every step and stores per-step disagreement (`disagreement.npz`, or `--laps 4 --name disagreement_4laps.npz`).
- `scripts/disagreement_scaling.py`, `scripts/crash_model.py`: fit how cumulative disagreement grows with time T, counting only cars still driving or charging crashed cars the maximum loss (4 per step) for the rest of the drive, and split the crash-penalty fit B = aT + bT² into the crash term L·h·T²/2 and the rest.
- `scripts/exponent_vs_labels.py`: the fitted exponent (crashed cars charged) against label budget, from `disagreement_scaling.py`'s CSV.
- `scripts/horizon_exchange.py`: R when performance is survival to step T rather than one lap.
- `scripts/expert_noise_footprint.py`: what small noise changes in expert data (error of copying the wheel angle; distance from the noise-free path).
- `scripts/mechanism_summary.py`: BC across the observation, jitter and start settings above.
- `scripts/probe_settings.py`: static steering probe (car off-center or off-angle on straights, wheels straight) across settings.
- `scripts/probe_dynamics.py`: how much each policy copies the wheel-angle input, recovery after the wheel is turned, and offsets on its own laps.
- `horizon_exchange.py`, `disagreement_scaling.py` and `crash_model.py` take any text label in place of a noise level, e.g. `"no wheel angle=outputs/sweep_h200_nosteer"`, and use only widths every setting has.

## Implementation

### Tracks

`data/tracks/{train,test}.npz` hold 1000 training and 200 test tracks. Each file stores only spline control points and the generator config, and `load_split` rebuilds the full geometry from them. `data/tracks/summary.json` records the config and per-split statistics.

The default splits are 8 m wide with turns no tighter than 6 m. Harder variants change one or both of those, keeping the same seed:

| Directory | Width | Tightest turn allowed |
|---|---|---|
| `data/tracks` | 8 m | 6 m |
| `data/tracks_w6`, `_w4`, `_w3`, `_w2.75`, `_w2.5`, `_w2.25`, `_w2` | 6, 4, 3, 2.75, 2.5, 2.25, 2 m | 6 m |
| `data/tracks_r5` | 8 m | 5 m |
| `data/tracks_r5_w4`, `_w3`, `_w2` | 4, 3, 2 m | 5 m |

Width only affects which candidates are rejected for running too close together, which none of these widths change, so variants with the same turn limit have identical track shapes. Lowering the turn limit admits extra tracks with tighter turns: at 5 m, about 22% of tracks have a turn tighter than 6 m.

```bash
uv run python -m racing_dagger.tracks                     # regenerate the default splits
uv run python -m racing_dagger.tracks --width 2 --min-radius 5 --out data/tracks_r5_w2   # a variant
uv run python -m racing_dagger.viz data/tracks/train.npz --out outputs/tracks_train.png
uv run pytest
```

### Car

`racing_dagger.car` is a batched PyTorch kinematic bicycle that drives at a constant 10 m/s and is steered by a normalized command in [-1, 1]. Each step moves the car along an exact arc. Steering is rate-limited, and optional AR(1) steering noise (`steer_noise`, `noise_corr`) sets how much the car drifts off its intended path. With the defaults, the tightest turn the car can make is 4.6 m in radius, below the tracks' 6 m minimum.

```bash
uv run python -m racing_dagger.car --out outputs/car_demo.png   # steering arcs and noise drift
```

### Track position and crashes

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

### Ray sensors

`racing_dagger.sensors.RaySensor` gives the learner its observation: a fan of rays from the car, each reading the distance to the first track edge it hits. The defaults are 9 rays spread over 180° (-90° to +90° around the heading) with a 30 m range, and a ray that sees no edge reads exactly 30. `read(track_id, index, pos, heading)` returns a `(B, n_rays)` tensor in meters, ordered right to left. It takes `index` from the tracker and checks only edge segments within ray range of the car.

```bash
uv run python -m racing_dagger.sensors --out outputs/sensors_demo.png   # rays and readings for three cars
```

### Expert

`racing_dagger.expert.PurePursuitExpert` is the scripted expert. Each step it takes the point 6 m ahead of the car along the true centerline and steers onto the circle that leaves the car along its heading and passes through that point. `act(position, car)` takes the tracker's `TrackPosition` and the `CarState` and returns commands in [-1, 1]. The expert never reads the ray sensors. `run_laps` drives cars with the expert from the start line and reports crashes, laps and sideways offsets.

The calibration tool sweeps lookahead and steering noise and reports the crash-free lap rate:

```bash
uv run python -m racing_dagger.expert --out outputs/expert_calibration   # results.json and calibration.png
```

### Rollouts and labeled data

`racing_dagger.rollout` drives cars with any policy and records what the learner saw alongside the expert's label for each state. Behavior cloning, DAgger and evaluation all use it.

`RacingEnv` puts the car, tracker, ray sensors and expert together on one set of tracks. The learner's observation is the ray distances divided by their range, then the current wheel angle divided by `max_steer`, and optionally the previous executed command (`ObsConfig`).

`rollout(env, policy, ...)` drives a batch of cars until each crashes, finishes `max_laps` or runs out of steps. With no policy the expert drives. With a policy, `beta` is the per-step probability of executing the expert's label instead. A crashed car is frozen and records nothing more, so every label comes from a state on the track. Each car reports whether it crashed, how far it got, and the squared error between the learner's commands and the expert's labels on the states it visited.

`collect(env, n_labels, horizon, policy=None, ...)` returns exactly `n_labels` labels from rollouts that start at random points on random tracks, and counts the environment steps it took. Each label carries the id of the rollout it came from, so held-out data can be split by whole rollouts. Without a policy that is behavior-cloning data; with the learner and `beta=0` it is one DAgger round.

```bash
uv run python -m racing_dagger.rollout --out outputs/rollout_demo.png   # expert vs. a hand-written ray policy
```

### Learner and training

`racing_dagger.policy.MLPPolicy` maps the observation to one steering command: `depth` hidden layers of `width` units and a linear output (`PolicyConfig`). `depth=0` gives a linear policy. The output is unclipped; `rollout` and the validation error clip it to [-1, 1].

`racing_dagger.train.train(data, policy_config, train_config)` fits a fresh policy with one fixed recipe, used for behavior cloning and every DAgger round at every label budget:

- hold out 10% of the rollouts, at least one, for validation. Whole rollouts are held out because consecutive steps are near-duplicates,
- AdamW for at most 100k steps on batches of 256, mean squared error on the expert's labels, with the learning rate falling from 1e-3 to zero along a cosine over those 100k steps,
- evaluate validation error every 250 steps, stop once it has not improved for 10k steps (but never before 20k), and return the checkpoint with the lowest. The rule was chosen from full-length validation curves; see the `train` module docstring.

`racing_dagger.evaluate.evaluate(env, policy, n_cars, laps)` drives a policy from random starts on held-out tracks. It reports the crash-free rate with its binomial standard error, the distribution of distance driven (mean, median, 10th and 90th percentiles), the learner's error against the expert on the states it visited, and where crashes happen: the tightest turn radius within 10 m before each crash. Per-car results are kept too.

**Choosing checkpoints by driving.** Validation error only measures imitation on states in the data, which for behavior cloning are the expert's. At 2 m wide, long training on large budgets kept lowering it while the policy drove worse and worse, so the lowest-validation checkpoint could be one of the worst drivers. By default, both training commands now hold out the last 100 of the 1000 training tracks (`--select-tracks 100`; data collection uses the other 900) and pass `train` an `evaluate.DrivingSelector`. It drives 64 cars for 400 steps from fixed starts on the held-out tracks and scores mean distance before crashing. Training scores the network every 10k steps, at the last step and at the lowest-validation checkpoint, and returns the best driver, breaking ties by validation error. This costs simulator steps but no expert labels, and DAgger's rounds use the same rule. `--select-tracks 0` restores choosing by validation error.

**Steering noise during collection.** `--noise` sets the steering noise while collecting data: behavior cloning's expert rollouts and all of DAgger's rollouts, expert- and learner-driven. The expert's labels are the commands it intends, so noisy data shows it recovering from drift. `--eval-noise` (default 0) sets the noise for evaluation and for choosing checkpoints by driving, so runs collected at different noise levels are scored on the same test. Reports record how many collection rollouts crashed.

**Observation and data switches.** `--no-steer-obs` (both commands) leaves the wheel angle out of the observation, giving 9 inputs instead of 10. `--start-lateral` and `--start-heading` (both commands) start collection rollouts up to that far off the centerline and off its direction. `--obs-jitter` and `--steer-jitter` (behavior cloning only) add fresh Gaussian noise to every training input, or only to the wheel-angle input, on each minibatch, leaving labels unchanged. Reports record all of them in `args`, and `reeval_disagreement.py` rebuilds each run's observation from there.

The training command collects expert data in 50-step rollouts by default, trains, evaluates 500 cars for 1 lap, and writes `report.json`, `eval_cars.npz`, `policy.pt` and `history.npz` (losses and learning rate at each evaluation). `--curve` also draws `curve.png`.

```bash
uv run python -m racing_dagger.train --labels 10000 --tracks-dir data/tracks_w3 --out outputs/bc   # BC, then drive on test tracks
```

### DAgger

`racing_dagger.dagger.dagger(env, n_labels, rounds=10, ...)` splits the label budget evenly over the rounds. Round 0 is expert-driven, exactly like behavior-cloning data. Every later round lets the previous round's policy drive (`beta = 0`) while the expert labels each state it reaches, and adds those labels to the pile. After each round a fresh network trains on all labels so far with the same recipe as behavior cloning; the last round's network is returned. Rollout length, random starts, training and evaluation all match behavior cloning, so the methods differ only in which states get labeled.

```bash
uv run python -m racing_dagger.dagger --tracks-dir data/tracks_w2 --labels 10000 --rounds 10 --out outputs/dagger
```

Small budgets get fewer rounds. Round 0 trains on its own data, so it needs two rollouts, one to hold out for validation (`--min-first-round-labels`, default two rollouts); every later round adds to that data and needs one full rollout (`--min-round-labels`, default one rollout). The most rounds up to 10 that fit are used, splitting the budget evenly when every round gets two rollouts and otherwise giving round 0 exactly two: with 200-step rollouts, 4 rounds at 1k labels (400, then 3 x 200), 9 at 2k, 10 from 3k up. The report records `rounds_used` and `round_sizes`. Its `report.json` has the same fields as behavior cloning's, plus one record per round: labels, rollouts, crashes, and the learner's error against the expert on the states it drove into.

### Exchange-rate sweep

`scripts/plan_sweep.sh` lists the runs of a grid (methods, track widths, label budgets, seeds) that don't have a report yet, in a run directory or in `reports.jsonl.gz`, one per line. `scripts/sweep_bc_dagger.sbatch` runs such a plan as a Slurm job array, one single-threaded run per core, each array task taking every N-th line so tasks share DAgger and behavior-cloning work. Width 8 m reads `data/tracks`; any other width `w` reads `data/tracks_w<w>`. A plan line may end with its own output directory and extra arguments (`LINE_SUFFIX` in `plan_sweep.sh`), so plans for several settings, such as noise levels, can be concatenated and run as one job. `scripts/analyze_sweep.py` turns the reports into the exchange rate R = BC labels / DAgger labels needed for each crash-free level, and draws performance, exchange-rate and imitation-error figures.

```bash
# on the cluster, from the repo root
WIDTHS="8 3 2.5 2" BUDGETS="1000 2000 3000 10000 30000 100000" scripts/plan_sweep.sh > outputs/sweep_bc_dagger/plan.txt
n=$(wc -l < outputs/sweep_bc_dagger/plan.txt)
sbatch --array=0-19 --cpus-per-task=$(( (n + 19) / 20 )) scripts/sweep_bc_dagger.sbatch
# then record the run directories and push the branch it prints
uv run python scripts/archive_runs.py outputs/sweep_bc_dagger
# locally, after pulling
uv run python scripts/analyze_sweep.py outputs/sweep_bc_dagger outputs/sweep_bc_dagger/analysis
```

### Investigation scripts

- `scripts/probe_steering.py` places cars off-center or off-angle on straight stretches of the 2 m test tracks and compares trained policies' steering with the expert's. Behavior cloning corrects heading errors like the expert but barely responds to sideways offsets, because expert data at zero noise never leaves the centerline; DAgger responds almost like the expert.
- `scripts/bc_length_vs_data.py` trains behavior cloning on 3k and 100k labels at 2 m for fixed lengths of 10k, 30k and 100k steps. At equal length up to 30k steps more labels drive better; 100k labels trained for 100k steps collapses.
- `scripts/plot_pure_pursuit.py` draws how the expert steers: one decision with its lookahead point and circle, recoveries from off-center starts, and a full lap colored by command.
- `scripts/compare_recipes.py` compares two sweeps, such as choosing checkpoints by validation error against choosing them by driving.
