# Local Neuro-Symbolic Fall Detection

Research prototype for subject-disjoint IMU fall-detection experiments. This is not a medical device and has not been clinically validated. Synthetic experiments do not establish clinical performance.

## Setup

Use Python 3.11 or another version supported by PyTorch:

```powershell
py -3.11 -m pip install -r requirements.txt
```

Run the lightweight contract checks without training: `py -3.11 -m unittest discover -s tests`.

Run commands from this project directory. Training and evaluation are started explicitly:

```powershell
py -3.11 main_run_experiments.py --use_synthetic --folds 5
py -3.11 main_experiment.py --use_synthetic --folds 5 --online-feedback none
py -3.11 main_run_experiments.py --dataset sisfall --data_path ./raw_sisfall --folds 0
py -3.11 main_run_experiments.py --dataset kfall --data_path ./raw_kfall --folds 0
```

`--folds 0` evaluates every subject, one held-out subject per fold; a positive number evaluates the first N sorted subjects. Every fold selects separate training, calibration and test subjects, and the frozen memory contains training subjects only. Evaluation rejects test-label feedback; `--online-feedback none` is the only supported mode. Synthetic mode defaults to two epochs for a fast smoke run; `--epochs 20` uses the full configured schedule. `--benchmark-baselines` additionally trains DeepConvLSTM, TCN and PatchTST-Lite in each fold. `--seed`, `--device`, `--results_dir` and `--config` control reproducibility and output. GPU execution depends on the installed PyTorch build.

The output includes per-window predictions, structured phase evidence and fusion masses for escalated rule-based decisions, split metadata and environment versions, a Markdown console table, a LaTeX table, three PDF figures and optional baseline metrics and tables. PyTorch deterministic algorithms are requested with warnings where an operation cannot comply; different hardware or dependency versions may still produce different results. Subject-paired Wilcoxon tests compare each ablation's per-subject clinical cost to the detector-only stage. Neural, memory and fused scores are not necessarily calibrated probabilities. The Pareto-named figure is an empirical replay of available full-system decisions ordered by detector uncertainty, not a guarantee of any specific improvement. No expected improvement is fabricated. If no qualifying example was escalated, a case trace is explicitly marked as a retrospective ungated demonstration and does not change measured decisions.

## Data formats

SisFall files are recursively discovered by names such as `F01_SA01_R01.txt`. The parser reads the first six comma-separated ADC columns as ADXL345 accelerometer and ITG3200 gyroscope, converts to g and deg/s, then uses polyphase 200-to-100 Hz resampling. KFall CSV names must identify subject and task, e.g. `S01T22R01.csv`, and have named `AccX`, `AccY`, `AccZ`, `GyrX`, `GyrY`, `GyrZ` columns in g and deg/s. Check the source release's units and column order before use; incompatible formats need an explicit conversion. KFall hard ADLs are operationally defined by peak acceleration above 3.2 g, not verified clinical activity annotations. SisFall hard ADLs use the requested D11/D13 codes; check their meaning in the dataset documentation before interpretation.

The saved NPZ contains `X` shaped `(N, 6, 300)`, `y`, `subject_id`, `activity_code`, `is_hard_adl`, `trial_id`, and `windowing_scheme`. All windows from one source recording share the same trial ID. The same sliding-window procedure is applied to both classes, without using the label to choose windows. Labels remain recording-level labels, so some windows in a fall recording may not contain the fall; event-level ground truth is needed for event-level claims. Preprocessed NPZ inputs must declare the scalar `windowing_scheme` value `label_independent_sliding_v1`; reprocess older files from raw recordings. This marker is a provenance assertion, not proof: independently verify imported datasets. Acceleration includes gravity by default because orientation and free-fall evidence require it. The SisFall parser offers `remove_gravity=True` for other analyses, but those windows must not be used with the orientation-based agent without redesigning its inputs.

## Conformal interpretation

Calibration uses finite-sample class-conditional order statistics and conservative tie handling. A direct-ADL false-negative bound and direct-fall false-positive bound are marginal over calibration and future examples under class-conditional exchangeability. A bound of 1% needs at least 99 exchangeable positive calibration examples to permit any direct ADL decision; similarly a 3% bound needs at least 33 negative examples for direct fall decisions. When a class is too small, its threshold is infinite and all samples are routed away from that direct path. Overlapping thresholds are widened conservatively. Correlated windows, selection of class-complete calibration subjects, and distribution shifts between subjects can violate exchangeability, so subject-disjoint splits alone do not provide a subject-level statistical guarantee. The downstream heuristic and triage policy are not covered by the direct-route bounds. These scores are not certified split-conformal risk control for a clustered LOSO population.

## Reasoning and policy

The system runs locally without a server or API key. Its four-phase serializer returns structured physical measurements. Dempster's rule combines discounted neural, memory, and post-impact verticality masses; the pignistic transform assigns half of the remaining uncertainty to each class. Source masses, conflict and the combined mass are reported. The fixed reliability weights and thresholds are illustrative, not learned or validated. Dempster's rule assumes appropriately independent evidence sources, but the neural prior and k-NN embeddings share the same model and sensor input, so independence is not established. The fused score is not a guaranteed calibrated clinical posterior. The verticality rule additionally assumes the sensor's z axis measures upright vertical acceleration; mounting orientation and gravity retention must be validated for each dataset.

## Leakage safeguards

The evaluator checks disjoint training, calibration and test subject IDs and rejects memory containing calibration or test subjects. Held-out labels do not update the model, gate or memory and are used only for metrics and retrospective case selection. Dataset loading rejects identical IMU windows assigned to different subject IDs; genuinely identical recordings may require manual investigation. Subject IDs must be accurate: slightly altered duplicate recordings or one person recorded under multiple IDs cannot be reliably detected from the arrays alone. Verify dataset provenance, participant identity, and recording-level splits independently.

Earlier output directories produced with oracle feedback or class-dependent window selection are not strict LOSO results and should not be used as evidence for this version. Any future online personalization study needs a separate prospective protocol with independently verified delayed labels and must not be reported as frozen-memory LOSO.

The action policy models alert loss as `fp_cost * (1-p)`, no-action loss as `fn_cost * p`, and monitoring loss as a fixed `monitor_cost`, assuming monitoring perfectly resolves uncertainty. Monitor is a positive binary triage decision. Direct gate classifications bypass the policy to preserve the direct-route interpretation; escalated decisions use the policy. Clinical cost `10*FN+FP` and accumulated monitoring cost are reported separately, so they should not be mistaken for a complete real-world intervention-cost model. Measurements and traces must be reviewed before any publication or clinical claim.