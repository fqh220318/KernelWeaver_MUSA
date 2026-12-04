# MUSA setup and run contract

Status: 2026-11-30. Applies to the `musa-port` branch of
`KernelWeaver_MUSA`. This page is the install/run entry point for MUSA
(`torch_musa`) machines; the CUDA instructions in the top-level README remain
the default for CUDA.

Evidence boundary: everything below is a software/installation contract. Unit
and CPU checks do not prove MUSA correctness or performance; a target-device run
is a separate, explicitly recorded step.

## 1. Prerequisites

- Linux x86_64 host with a visible MUSA device.
- Python 3.10.
- A MUSA SDK installed on the machine (typically `/usr/local/musa`).
- A `torch` + `torch_musa` pair that is matched to that SDK. These wheels are
  installed from the vendor channel for your machine, **before** this project's
  Python dependencies, and must not be upgraded by pip afterwards.

Verify the pair before installing anything else:

```bash
python -c "import sys, torch; print(sys.version.split()[0], torch.__version__)"
python -c "import torch_musa; print(torch_musa.__version__)"
python -c "import torch; print(torch.musa.is_available())"
```

All three must succeed on the target machine. If `torch.musa` is missing, stop:
the `musa` extra below installs no torch and will not repair that.

## 2. Fresh clone and install

```bash
git clone --branch musa-port https://github.com/fqh220318/KernelWeaver_MUSA.git
cd KernelWeaver_MUSA
python -m pip install -e ".[musa,test]"
```

Do **not** run `pip install -e ".[benchmark,test]"` on a MUSA machine: the
`benchmark` extra pins `torch>=2.7` and would replace the paired torch_musa
stack. The `musa` extra contains only framework Python dependencies and has no
torch requirement.

The in-repo `KernelBench/` gitlink stays pinned to the CUDA upstream commit
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`; it is the CUDA fixed point and is
not used by `run-musa`.

## 3. Evaluation checkout contract

`run-musa` requires an external, MUSA-aware evaluation checkout. It must
provide:

| Entry | Required when | Purpose |
| --- | --- | --- |
| `src/kernelbench/gpu.py` | always | MUSA platform abstraction (`is_gpu_available`, `get_gpu_platform`, ...) |
| `musa_operator_eval/evaluator/run_task.py` | `--judge run_task` | official judge |

Point at it with `--kernelbench-root` (preferred) or
`KERNELWEAVER_KERNELBENCH_ROOT`. `--judge-repo` is accepted as the same root;
when both explicit flags are given they must resolve to the same directory.

Root resolution order:

1. `--kernelbench-root` and/or `--judge-repo` (must agree when both are given),
2. `KERNELWEAVER_KERNELBENCH_ROOT`,
3. the `kernelbench_root` value of the selected runtime profile.

The resolved root is used for the builtin evaluator, the official judge and the
`run_meta.eval_repo` / `run_meta.judge.eval_repo` records. The imported
`kernelbench` package must live inside that root.

Failure modes are explicit and non-fallback:

- missing `src/kernelbench/gpu.py` → run refused;
- missing `run_task.py` with `--judge run_task` → run refused;
- `--kernelbench-root` and `--judge-repo` naming different directories → run refused;
- pointing at the in-repo CUDA `KernelBench/` gitlink → run refused;
- a `kernelbench` imported from anywhere else → evaluation fails with
  `musa_environment_error` naming both paths.

## 4. Smoke run

```bash
export KERNELWEAVER_KERNELBENCH_ROOT=/path/to/MUSA_Operator_Compliance
python stark_cli.py run-musa \
  --task-dir /path/to/task-package \
  --kernelbench-root "$KERNELWEAVER_KERNELBENCH_ROOT" \
  --candidate /path/to/model_new.py \
  --judge run_task \
  --output-dir runs/musa_smoke
```

Exit codes:

- `run-musa` returns 0 when the command completed and the run record was saved;
  this is an exploration contract, not a claim that the candidate was correct or
  that the judge passed.
- `--require-judge-pass` (only valid together with `--judge run_task`) makes the
  process return 2 when the official judge did not pass, after
  `run.json`, `best_code.py` and the judge record have been written.
- `--judge-static-only` combined with `--require-judge-pass` is rejected:
  a static-only judge pass is not a hardware or full-correctness pass.

## 5. Recorded provenance

`run.json["run_meta"]` records the resolved evaluation repo and its commit
(`eval_repo`, `eval_repo_source`, `judge_commit`), the judge payload
(`returncode`, `timed_out`, `passed`, `report_path`, `report_sha256`) and, when
the evaluation checkout provides `musa_operator_eval/evaluator/collect_environment.py`,
the snapshot / device-instance identity.

## 6. Version record (non-binding)

Values collected on the development host on 2026-11-30, for reproducibility of
the current development stack only — they are not a supported matrix and do not
extend to other machines:

| Item | Collected value |
| --- | --- |
| Python (MUSA env) | 3.10.8 |
| torch | 2.2.0 |
| torch_musa | 1.3.0+81caf0a |
| Python (CPU test env) | 3.10.19 |
| MUSA SDK path | `/usr/local/musa` |

Re-collect on the target machine before publishing any compatibility claim.

## 7. Troubleshooting

| Symptom | Cause | Action |
| --- | --- | --- |
| `not a MUSA-aware KernelBench fork: .../src/kernelbench/gpu.py is missing` | wrong `--kernelbench-root` | point at the MUSA evaluation checkout |
| `--kernelbench-root and --judge-repo must name the same evaluation repo root` | two different checkouts | pass one root, or make both flags equal |
| `... is the in-repo KernelBench gitlink` | runtime profile default resolved to `KernelBench/` | pass `--kernelbench-root` or set the env var |
| `imported kernelbench from ..., which is outside ...` | a CPU/CUDA `kernelbench` is installed or `PYTHONPATH` points elsewhere | uninstall it or remove the extra path; do not mix checkouts |
| `kernelbench.gpu is not importable` | evaluation checkout missing from the path | set `KERNELWEAVER_KERNELBENCH_ROOT` |

## 8. What is not proven

Passing `python -m unittest` or a `--judge-static-only` run does not prove MUSA
numerical correctness, performance, or that the official judge would pass on
hardware. Record device identity and judge output for any hardware claim, and
keep CPU/static and target-device evidence separate.
