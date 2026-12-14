# How Much Is a Free Step Worth? Extrapolation in Gradient Descent

Anonymous numerical supplement. Python 3.12, CPU only. No dataset downloads, credentials, network services or external project directories are needed after dependency installation. Extract the archive before running. Use a writable directory and leave Python assertions enabled.

## Getting started

Install with `python -m pip install -r requirements-cpu.txt` for verification, plotting and the CPU benchmarks. Use `python -m pip install -r requirements.txt` for the optional SDP solves as well. In VS Code, select that interpreter, open run.py, choose MODE and run the file. Alternatively run one of the commands below from this folder.

| Command | Computation |
|---|---|
| python run.py verify | Default. Check the archived PEP records, verify rational bounds, test the planar construction, reconstruct paired summaries and independently check ridge regression by SVD. |
| python run.py plots | Render the six figures from the packaged inputs in figures/. |
| python run.py cpu | Recompute convex benchmarks, ablations, window scans, stochastic controls, summaries and plots. |
| python run.py pep | Recompute the numerical SDPs and auxiliary task records into pep/outputs/. The largest SDPs may take substantial time and memory. |
| python run.py all | Run all stages, including optional SDP solves. |

## Map to the paper

* Introduction illustration. src/draw_intro_spaced.py computes actual six-query trajectories. Its parameters illustrate feedback and are distinct from the certified schedule.
* Terminal gain and two-step feedback. pep/code/explore_factor.py searches coefficients at five small budgets. pep/code/mechanism_pairs.py compares terminal-pair and periodic schedules. pep/finite_gain_certificate.py verifies the six large-budget brackets using integer and rational arithmetic. src/draw.py produces fig1-mechanism.
* General step sizes. certificates/gh-finite-exact.py verifies the tabulated candidates in gh-finite-test.json using rational pivots. gh-finite-test.py is the optional numerical candidate generator. gh-plane-verify.py checks the 24 planar profiles numerically.
* Additivity and warm-up. pep/code/launch_ablation.py generates the schedules. pep/verify.py checks the archived solutions and the four schedules at the third cycle. pep/normalized_pep.csv contains the normalized comparisons.
* Period length and calls. src/period_experiment.py runs 3 scikit-learn tasks, 5 seeds and 8 step sizes. checks/periods.csv and checks/pairs.csv contain paired observations. src/verify_windows.py produces all_controls.csv and threshold.csv. src/verify_long.py extends the last step size to a window of 1594. src/spectral_check.py checks 400 ridge endpoints.
* Stochastic controls. noise/noise_control.py compares exact moments with paired Gaussian simulations (seed 20261212, 2^20 paths). See noise/moments.csv and noise/stationary.csv.
* src/draw_appendix.py draws the record construction, period comparison, first saving and noise controls. Times New Roman is used when installed, otherwise DejaVu Serif.

## Outputs and numerical precision

Run modes refresh derived CSV, JSON and figure files in place. Keep an untouched archive for comparison. The solver reference inputs in pep/data/ are kept separate from new solves. Figures and strict checks always use the archived PEP inputs by default, including in all mode. To inspect new solves, compare the JSON files with matching names in pep/outputs/ and pep/data/. To redraw using them, copy those output JSON files into pep/data/ in a separate extracted copy, retaining finite_gain_bounds.json. Solver statuses, residuals and last digits can vary. The reference checks use the reported tolerances. The rational certificates do not depend on solver status.
