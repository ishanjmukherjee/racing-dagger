#!/bin/bash
# Regenerate every figure in outputs/ from the code and data in the repository.
#
# Module demos, expert calibrations and track grids are recomputed from
# scratch (seconds to a few minutes on a laptop). Sweep figures are redrawn
# from the reports in outputs/sweep_*/reports.jsonl.gz; nothing is retrained.
# The steering and dynamics probes need trained policies, and the crash-timing,
# disagreement and horizon figures need per-run .npz files, so the run
# directories of the sweeps they read are downloaded first (scripts/fetch_runs.py).
#
# Usage, from the repository root: scripts/regenerate_figures.sh

set -euo pipefail
cd "$(dirname "$0")/.."
PY="uv run python"
O=outputs
NOISES="0 0.0005 0.002 0.005 0.01 0.025 0.2 0.3 0.4 0.5 0.7"
sweep_dir() { [[ $1 == 0 ]] && echo $O/sweep_h200 || echo $O/sweep_h200_noise$1; }

# Run directories that the crash-timing, disagreement, horizon and probe figures read.
$PY scripts/fetch_runs.py $O/sweep_bc_dagger $O/sweep_h200 $O/sweep_h200_noise{0.0005,0.002,0.005,0.2} \
  $O/sweep_h200_nosteer $O/sweep_h200_steerjitter0.01 $O/sweep_h200_starts

# Module demos and track grids.
$PY -m racing_dagger.car --out $O/car_demo.png
$PY -m racing_dagger.tracking --out $O/tracking_demo.png
$PY -m racing_dagger.sensors --out $O/sensors_demo.png
$PY -m racing_dagger.rollout --out $O/rollout_demo.png
$PY -m racing_dagger.viz data/tracks/train.npz --out $O/tracks_train.png
$PY -m racing_dagger.viz data/tracks/test.npz --out $O/tracks_test.png

# Expert calibration: lookahead x noise grids, and clean-driving checks per track split.
$PY -m racing_dagger.expert --out $O/expert_calibration
$PY -m racing_dagger.expert --tracks data/tracks_r5/test.npz --lookahead 4.5 6.0 8.0 --noise 0.0 0.3 0.6 0.8 \
  --out $O/expert_calibration_r5
for w in 6 4 3 2.5 2; do
  $PY -m racing_dagger.expert --tracks data/tracks_w$w/test.npz --lookahead 4.5 6.0 --noise 0.0 0.3 0.6 \
    --out $O/expert_calibration_w$w
done
for split in tracks_r5 tracks_r5_w4 tracks_r5_w3 tracks_r5_w2 tracks_w2; do
  $PY -m racing_dagger.expert --tracks data/$split/test.npz --lookahead 6.0 --noise 0.0 --laps 2 \
    --out $O/expert_check_$split
done
for w in 2.75 2.25; do
  $PY -m racing_dagger.expert --tracks data/tracks_w$w/test.npz --lookahead 6.0 --noise 0.0 --laps 2 \
    --out $O/expert_check_w$w
done

# Per-sweep figures: performance, exchange rate, imitation error, isotonic fit.
$PY scripts/analyze_sweep.py $O/sweep_bc_dagger $O/sweep_bc_dagger/analysis "50-step rollouts, checkpoint by validation"
$PY scripts/analyze_sweep.py $O/sweep_drivesel $O/sweep_drivesel/analysis "50-step rollouts"
for n in $NOISES; do
  d=$(sweep_dir $n)
  simple=""; if [[ $n == 0 ]]; then simple=--simple-fig1; fi  # the Figure 1 in the blog post
  $PY scripts/analyze_sweep.py $d $d/analysis "collection noise $n" $simple
  $PY scripts/plot_isotonic.py $d $d/analysis/isotonic_fit.png "collection noise $n"
done

# Comparisons across sweeps.
$PY scripts/compare_recipes.py $O/sweep_bc_dagger $O/sweep_drivesel $O/sweep_drivesel/compare_recipes.png
$PY scripts/compare_recipes.py $O/sweep_drivesel $O/sweep_h200 $O/sweep_h200/compare_rollout_length.png \
  "50-step rollouts" "200-step rollouts"
noise_args=(); analysis_args=()
for n in $NOISES; do d=$(sweep_dir $n); noise_args+=("$n=$d"); analysis_args+=("$n=$d/analysis"); done
$PY scripts/noise_summary.py $O/noise_summary.png 200 "${analysis_args[@]}"
$PY scripts/fig3_grid.py $O/fig3_all_noise.png "${noise_args[@]}"
grid=(); for n in 0 0.002 0.005 0.025 0.2; do grid+=("$n=$(sweep_dir $n)"); done
$PY scripts/performance_grid.py $O/performance_all_noise.png "${grid[@]}" --widths 3 2.5 2 --bands
$PY scripts/isotonic_grid.py $O/isotonic_all_noise.png "${grid[@]}" --widths 3 2.5 2
$PY scripts/crash_timing.py $O/crash_timing_noise0_0.2.png "noise 0=$O/sweep_h200" "noise 0.2=$O/sweep_h200_noise0.2"

# Disagreement with the expert along the drive (needs disagreement.npz).
dt=$O/disagreement_time
mkdir -p $dt
two=("0=$O/sweep_h200" "0.2=$O/sweep_h200_noise0.2")
# Plots A (disagreement at each step) and B (summed to step T) at every axis
# scale, with and without the crash penalty; plot C (cars still driving) at
# every axis scale.
for xs in linear log; do
  for ys in linear log; do
    for plot in A B; do
      $PY scripts/plot_disagreement_time.py $dt/${plot}_${xs}_${ys}.png "${two[@]}" --plot $plot --xscale $xs --yscale $ys
      $PY scripts/plot_disagreement_time.py $dt/${plot}_${xs}_${ys}_crash_penalty.png "${two[@]}" --plot $plot \
        --xscale $xs --yscale $ys --crash-penalty
    done
    $PY scripts/plot_disagreement_time.py $dt/C_${xs}_${ys}.png "${two[@]}" --plot C --xscale $xs --yscale $ys
  done
done
# Linear vs quadratic growth of summed disagreement, and the crash-accounting
# model (figures and CSVs of every fit).
$PY scripts/disagreement_scaling.py $dt/scaling "${two[@]}"
$PY scripts/crash_model.py $dt/crash_model "${two[@]}"
$PY scripts/crash_model.py $dt/crash_model_from_step20 "${two[@]}" --start-step 20
# The same on the four-lap re-evaluations (needs disagreement_4laps.npz).
d4=$O/disagreement_time_4laps
mkdir -p $d4
four=(--name disagreement_4laps.npz --laps 4)
$PY scripts/disagreement_scaling.py $d4/scaling "${two[@]}" "${four[@]}"
$PY scripts/crash_model.py $d4/crash_model "${two[@]}" "${four[@]}"
$PY scripts/crash_model.py $d4/crash_model_from_step20 "${two[@]}" "${four[@]}" --start-step 20
$PY scripts/exponent_vs_labels.py $d4/scaling.csv $d4/exponent_vs_labels.png
# Exchange rate against horizon: policies scored by survival to step T (and,
# with disagreement_4laps.npz files, crash-free over 1-4 laps).
mkdir -p $O/horizon
$PY scripts/horizon_exchange.py $O/horizon/horizon_exchange "${two[@]}"

# Investigations.
$PY scripts/probe_steering.py $O/sweep_bc_dagger $O/investigation/steer_probe.png
$PY scripts/plot_expert_data.py $O/investigation/expert_data.png
$PY scripts/plot_expert_data.py $O/investigation/expert_data.png --shared-axes
$PY scripts/plot_expert_examples.py $O/investigation/expert_examples.png
$PY scripts/plot_pure_pursuit.py $O/investigation/pure_pursuit.png
echo "regenerated all figures"

mkdir -p $O/mechanism
$PY scripts/analyze_sweep.py $O/sweep_h200_nosteer $O/sweep_h200_nosteer/analysis "no wheel angle"
$PY scripts/analyze_sweep.py $O/sweep_h200_nosteer_noise0.002 $O/sweep_h200_nosteer_noise0.002/analysis "no wheel angle, collection noise 0.002"
$PY scripts/expert_noise_footprint.py $O/mechanism/expert_noise_footprint
$PY scripts/mechanism_summary.py $O/mechanism/bc_settings \
    "noise 0=$O/sweep_h200" "noise 0.002=$O/sweep_h200_noise0.002" \
    "no wheel angle=$O/sweep_h200_nosteer" "no wheel angle, noise 0.002=$O/sweep_h200_nosteer_noise0.002" \
    "wheel-angle jitter 0.0005=$O/sweep_h200_steerjitter0.0005" "wheel-angle jitter 0.002=$O/sweep_h200_steerjitter0.002" \
    "wheel-angle jitter 0.01=$O/sweep_h200_steerjitter0.01" \
    "all-input jitter 0.002=$O/sweep_h200_jitter0.002" "all-input jitter 0.01=$O/sweep_h200_jitter0.01" \
    "offset starts=$O/sweep_h200_starts"
$PY scripts/mechanism_summary.py $O/mechanism/bc_settings_main \
    "noise 0=$O/sweep_h200" "noise 0.002=$O/sweep_h200_noise0.002" "no wheel angle=$O/sweep_h200_nosteer" \
    "wheel-angle jitter 0.01=$O/sweep_h200_steerjitter0.01" "all-input jitter 0.01=$O/sweep_h200_jitter0.01" \
    "offset starts=$O/sweep_h200_starts" --widths 3 2.5 2 --dagger "noise 0"
for w in 2 3; do
  $PY scripts/probe_settings.py $O/mechanism/steer_probe_w$w --width $w \
      "noise 0=$O/sweep_h200" "noise 0.002=$O/sweep_h200_noise0.002" "noise 0.2=$O/sweep_h200_noise0.2" \
      "no wheel angle=$O/sweep_h200_nosteer" "wheel-angle jitter 0.01=$O/sweep_h200_steerjitter0.01" \
      "offset starts=$O/sweep_h200_starts"
done
for w in 2 3; do
  $PY scripts/probe_dynamics.py $O/mechanism/dynamics_w$w --width $w \
      "noise 0=$O/sweep_h200" "noise 0.0005=$O/sweep_h200_noise0.0005" "noise 0.002=$O/sweep_h200_noise0.002" \
      "noise 0.005=$O/sweep_h200_noise0.005" "noise 0.2=$O/sweep_h200_noise0.2" \
      "no wheel angle=$O/sweep_h200_nosteer" "wheel-angle jitter 0.01=$O/sweep_h200_steerjitter0.01"
done
wheel=("noise 0=$O/sweep_h200" "no wheel angle=$O/sweep_h200_nosteer")
$PY scripts/horizon_exchange.py $O/mechanism/horizon_exchange "${wheel[@]}"
$PY scripts/disagreement_scaling.py $O/mechanism/scaling_4laps "${wheel[@]}" --name disagreement_4laps.npz --laps 4
$PY scripts/crash_model.py $O/mechanism/crash_model_4laps "${wheel[@]}" --name disagreement_4laps.npz --laps 4
