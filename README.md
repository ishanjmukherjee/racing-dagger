# racing-dagger

How many behavior-cloning (BC) labels match DAgger, and why, in a top-down 2D racing task.

A kinematic bicycle drives at 10 m/s on random closed tracks 2-8 m wide. A pure-pursuit expert sees the true centerline; the learner (MLP, 2x64) sees 9 distance rays and the current wheel angle. BC trains on 200-step expert rollouts; DAgger spends the same labels over up to 10 rounds. The score is the share of cars that finish a lap of an unseen test track. The exchange rate R(p) is BC labels ÷ DAgger labels needed to reach crash-free rate p (1k-100k labels, 25 BC and 5 DAgger seeds; "≥" marks a lower bound where BC never gets there).

## Findings

**1. The gap opens on narrow tracks and grows with horizon.** With noise-free collection, R at 95% crash-free is 21 on 3 m tracks, 43 on 2.75 m, and ≥13-41 at 2.5 m and narrower; on 8 m tracks both reach 100% by 10k labels. Scoring survival to step T, R on 3 m rises from 5 to 8 as T goes from 200 to 500. Over four laps BC loses up to 6 points after the first lap, DAgger at most 0.4.

![Exchange rate by track width](outputs/sweep_h200/analysis/fig2_exchange_rate.png)

[R against horizon](outputs/horizon/horizon_exchange.png).

**2. Tiny collection noise erases most of it.** Steering noise of 0.005 of full lock (about 3 mm of drift) brings R to 2-5 on every width, and 0.2 to about 1, though the expert's states reach no further from the centerline.

![Exchange rate against collection noise](outputs/noise_summary.png)

R against how far the expert's data reaches from the centerline: [`noise_summary_reach.png`](outputs/noise_summary_reach.png).

**3. Error compounding looks linear or quadratic depending on how crashes are counted.** Over four laps, cumulative disagreement grows about linearly in T for both methods (exponent 0.7-1.15) counting only cars still driving. Charging a crashed car the maximum loss for the rest of the drive, BC grows as T^1.5-1.8. The quadratic term is almost entirely crashes (it matches L·h·T²/2 for crash rate h to within 7-18%) and is 25-130x larger for BC; DAgger's rare crashes make it superlinear too on narrow tracks.

![Disagreement growth over four laps, crashes charged](outputs/disagreement_time_4laps/scaling_crash_penalty.png)

The same counting only cars still driving: [`scaling.png`](outputs/disagreement_time_4laps/scaling.png).

The figure above is at 10k labels; [across budgets of 1k-100k](outputs/disagreement_time_4laps/exponent_vs_labels.png), the exponent is about 1 once a method stops crashing and 1.5-2 while it still crashes, so at noise 0 DAgger falls to about 1 by roughly 17k labels while BC on 2-3 m tracks stays at 1.5-2, and at noise 0.2 the two methods track each other.

**4. Most of the gap comes from BC copying the wheel angle.** Without noise, the observed wheel angle is the expert's previous command, and copying it matches the label about as well as BC's held-out error. BC leans on it (command slope 0.8-0.9 against that input, where 1 is pure copying), so its steering errors persist from step to step. Its error on its own states is 65-420x its held-out error, and placed off-center on a straight it barely steers back.

| BC, 10k labels, crash-free % | 3 m | 2.5 m | 2 m |
|---|---|---|---|
| noise 0 | 90 | 57 | 39 |
| no wheel-angle input | **99.7** | **99.4** | **97.7** |
| jitter only the wheel-angle input (0.01) during training | 99.5 | 99.4 | 97.0 |
| jitter all inputs (0.01) during training | 97.6 | 86.6 | 48.9 |
| start collection off the centerline (0.3 m, 0.1 rad) | 98.3 | 93.6 | 66.3 |
| DAgger, noise 0 | 98.8 | 99.4 | 99.4 |

This is not missing coverage. BC trained on the same expert data without the wheel angle corrects offsets as hard as the expert (1.1-1.2x). Its R at 95% is 0.4-0.8 on 3-2.5 m and 2.7-2.9 on 2.25 and 2 m (10 seeds of each method), and barely grows with horizon. It loses at most 0.2 points between the first and fourth lap. The large R at noise 0 is mostly causal confusion, a feature that predicts the expert's labels but not the right action off its path, rather than the T² compounding of the classic BC bound.

![Steering probe on 2 m straights](outputs/mechanism/steer_probe_w2.png)

![Exchange rate against horizon, with and without the wheel angle](outputs/mechanism/horizon_exchange.png)

Small noise acts on the same channel. Noise 0.002 does not teach BC to correct offsets, but it lowers the copying slope from 0.78 to 0.69 on 3 m, enough for a steering error to fade. After a kick to the wheel, the car peaks at 0.075 of the half-width off center instead of drifting to 0.21. On 2 m the slope barely moves (0.92 to 0.89), and noise 0.002 helps much less.

![Wheel-angle copying, recovery and own-lap offsets on 3 m](outputs/mechanism/dynamics_w3.png)

More: [the table's settings across budgets](outputs/mechanism/bc_settings_main.png), [what small noise changes in expert data](outputs/mechanism/expert_noise_footprint.png).

## Using the code

Clone without the history, which is about 2 GB:

```bash
git clone --depth 1 https://github.com/ishanjmukherjee/racing-dagger.git
```

```bash
uv run pytest
uv run python -m racing_dagger.train  --tracks-dir data/tracks_w3 --labels 10000 --horizon 200 --out outputs/bc
uv run python -m racing_dagger.dagger --tracks-dir data/tracks_w3 --labels 10000 --horizon 200 --out outputs/dagger
uv run python scripts/fetch_runs.py outputs/sweep_h200   # a sweep's checkpoints and per-car results
scripts/regenerate_figures.sh   # every committed figure, from committed results
```

Implementation details and sweep layout are in [AGENTS.md](AGENTS.md).
