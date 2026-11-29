# New Server / GPU Run Guide

This guide describes how to reproduce the fall-detection experiments without dataset mixing, GPU misconfiguration, subject leakage, or smoke-only reporting.

## 1. Clone and Prepare the Repository

Clone the repository and download the Git LFS dataset files:

```powershell
git clone https://github.com/hdharpure9922/agentic_ai_fall.git
cd agentic_ai_fall
git lfs install
git lfs pull
```

Do not copy `.venv`, `chat.json`, raw dataset archives, or other server-specific folders from the old server.

## 2. Verify the Dataset Files

The repository should contain:

```text
datasets/kfall_preprocessed.npz
datasets/mobifall_preprocessed.npz
datasets/sisfall_preprocessed.npz
```

Each NPZ must contain:

- `X`: IMU windows shaped `(N, 6, 300)`
- `y`: binary fall/ADL labels
- `subject_id`: subject identifier
- `activity_code`: activity/task code
- `is_hard_adl`: hard-ADL marker
- `trial_id`: recording/trial identifier
- `windowing_scheme`: exactly `label_independent_sliding_v1`

Validate all files before training:

```powershell
python -c "import glob,numpy as np; [(lambda p,d: print(p, d['X'].shape, len(set(d['subject_id'].tolist())), str(d['windowing_scheme']))) (p,np.load(p,allow_pickle=True)) for p in glob.glob('datasets/*preprocessed.npz')]"
```

Do not use synthetic data for the final full experiment.

## 3. Python Environment

Use a supported Python 3.11 or 3.12 environment. Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA CUDA, install a CUDA-enabled PyTorch build matching the server's NVIDIA driver. A typical verification command is:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

For an Intel XPU server:

```powershell
python -c "import torch; print(torch.__version__, hasattr(torch,'xpu'), torch.xpu.is_available() if hasattr(torch,'xpu') else False)"
```

Use exactly one accelerator mode:

- NVIDIA server: `--device cuda`
- Intel XPU server: `--device xpu`
- CPU fallback: `--device cpu`, but this is not recommended for full runs

Do not start the same dataset in two processes on the same GPU.

## 4. Strict LOSO Requirements

Always run:

- `--folds 0` for every subject in the eligible binary subject set
- `--epochs 25` for the upgraded schedule
- `--benchmark-baselines` for the complete baseline comparison
- `--seed 42` for the reference run
- `--online-feedback none`
- A dedicated result directory for each dataset

The evaluator enforces subject-disjoint training, calibration, test, and memory subjects. It rejects identical windows assigned to different subjects and refuses test feedback in LOSO mode.

## 5. Full MobiFall Run

```powershell
python main_run_experiments.py --dataset mobifall --data_path .\datasets\mobifall_preprocessed.npz --device cuda --folds 0 --epochs 25 --benchmark-baselines --seed 42 --results_dir .\results_mobifall_fixed25_cuda
```

Replace `cuda` with `xpu` only on an Intel XPU server.

## 6. Full KFall Run

```powershell
python main_run_experiments.py --dataset kfall --data_path .\datasets\kfall_preprocessed.npz --device cuda --folds 0 --epochs 25 --benchmark-baselines --seed 42 --results_dir .\results_kfall_fixed25_cuda
```

Replace `cuda` with `xpu` only on an Intel XPU server.

## 7. Full SisFall Run

```powershell
python main_run_experiments.py --dataset sisfall --data_path .\datasets\sisfall_preprocessed.npz --device cuda --folds 0 --epochs 25 --benchmark-baselines --seed 42 --results_dir .\results_sisfall_fixed25_cuda
```

Replace `cuda` with `xpu` only on an Intel XPU server.

## 8. Sequential Execution

Run one dataset at a time on one GPU:

1. MobiFall
2. KFall
3. SisFall

Do not start three terminals on a shared GPU for full runs. This can reduce speed and create memory contention.

For background execution on Windows, use a terminal/PowerShell job or task scheduler. Always capture a log and exit code:

```powershell
python main_run_experiments.py --dataset sisfall --data_path .\datasets\sisfall_preprocessed.npz --device cuda --folds 0 --epochs 25 --benchmark-baselines --seed 42 --results_dir .\results_sisfall_fixed25_cuda *> .\sisfall_fixed.log
```

Confirm completion by checking:

- `predictions.json`
- `baseline_metrics.json`
- `baseline_table.md`
- `baseline_table.tex`
- `jbhi_ablation_table.tex`
- All PDF files under `figures/`

## 9. Memory and Batch Size

Default batch size is configured in:

```text
configs/default_config.yaml
```

For an 8 GB GPU, start with:

```yaml
model:
  batch_size: 32
  epochs: 25
```

Reduce to 16 or 8 if CUDA/XPU memory errors occur. Batch size should be consistent across reruns only after GPU/driver compatibility is confirmed.

## 10. 10-Channel Input Contract

The primary and baseline models should receive raw `(N,6,300)` IMU tensors. The model implementation computes:

1. Accelerometer SMV
2. Gyroscope SMV
3. 3D jerk magnitude
4. Dynamic tilt cosine

Do not feed a pre-augmented `(N,10,300)` tensor into a model that augments internally, or the Conv1d channels may double.

## 11. Loss and Training Contract

The upgraded run should use:

- Binary focal loss
- AdamW
- Cosine annealing
- 25 epochs
- Gradient norm clipping
- Deterministic seed setup
- No test-label feedback

The focal-loss configuration is in `main_run_experiments.py`.

## 12. Conformal Gate Contract

The conformal gate must calibrate thresholds only on the calibration subjects. The test set must not influence:

- `t_low`
- `t_high`
- Fusion weights
- Policy thresholds
- k-NN memory

The 1% false-negative target is a calibration-fold bound under exchangeability assumptions; it is not a subject-level clinical guarantee.

## 13. Memory and Fusion Contract

The memory bank must contain:

- Training subjects only
- Training embeddings
- Training-window summaries
- Balanced fall/hard-ADL retrieval

No calibration or test subject may enter memory.

The final system must use:

- Neural probability
- k-NN probability
- Four-phase biomechanical evidence
- Dempster-Shafer fusion
- Cost-aware `{Alert, Monitor, No Action}` policy

## 14. Elderly and ADL Subject Coverage

SisFall contains elderly subjects `SE01–SE15`. Every subject should be retained as a valid held-out test fold if preprocessing labels are accurate.

An ADL-only subject can be a valid LOSO test subject even if the training and calibration folds contain both classes. Do not artificially remove a subject simply because it has no fall windows.

## 15. Required Publication Artifacts

For every dataset, verify:

- `baseline_metrics.json`
- `baseline_table.md`
- `baseline_table.tex`
- `jbhi_ablation_table.tex`
- `predictions.json`
- `figures/fig_ablation_ladder_bars.pdf`
- `figures/fig_pareto_escalation_vs_cost.pdf`
- `figures/fig_reliability.pdf`
- `figures/fig_hard_adl_confusion.pdf`
- `figures/fig_conformal_risk.pdf`
- `figures/fig_qualitative_trace.pdf`

## 16. Metrics to Verify

Record both window-level and subject-level metrics:

- Sensitivity
- Specificity
- Macro-F1
- Clinical cost `10*FN + FP`
- Escalation rate
- ECE
- Brier score
- Wilcoxon paired subject-cost p-value
- McNemar p-value
- Latency per window
- False alarms per 24 hours
- Mean ± standard deviation across LOSO folds

Do not report 100% everywhere as a clinical success without checking for duplicate windows or subject leakage.

## 17. Evidence of Rerun Completion

A rerun is complete only when:

- The process exit code is 0
- The final output directory contains `predictions.json`
- Every held-out subject appears in fold metadata
- Baseline and ablation metrics are present
- PDF figures are non-empty
- The environment field records the actual `cuda` or `xpu` device
- No test-label feedback records exist

## 18. Recommended Rerun Order

On a dedicated GPU server:

1. Run MobiFall.
2. Run KFall.
3. Run SisFall.
4. Validate artifacts.
5. Compare the ablation ladder.
6. Audit full-system improvements.

Do not claim the system is publication-ready until the full system improves clinical cost and specificity over the detector on the primary datasets.

## 19. Absolute Prohibited Practices

Do not:

- Mix raw datasets or subjects across datasets
- Train on synthetic data and present it as real-data evidence
- Reuse test subjects in training, calibration, or memory
- Use test labels for online feedback
- Hardcode conformal thresholds
- Hardcode `acc_z` as verticality
- Count every `Monitor` as a guaranteed fall without phase evidence
- Report smoke runs as full LOSO evidence
- Compare baselines on different subject splits
- Claim a conformal clinical guarantee for correlated windows or shifted populations

## 20. Quick Verification Commands

```powershell
python -m unittest discover -s tests
python -c "import torch; print(torch.__version__, torch.cuda.is_available() if torch.cuda.is_available else False)"
python -c "import json,glob,os; [(lambda d,p: print(os.path.dirname(p),len(d['folds']),d['environment']))(json.load(open(p)),p) for p in glob.glob('results_*/predictions.json')]"
```

Before any publication submission, inspect every result JSON and independently verify that subject IDs, fold counts, class counts, and final metrics match the dataset and LOSO protocol.
