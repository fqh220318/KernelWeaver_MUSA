# KernelWeaver

PyramidKernel GPU kernel optimization with task-local tree memory, persistent
cross-task experience, and a frozen public-source Wiki.

This is the MUSA port branch (`musa-port`) of the upstream
[KernelWeaver](https://github.com/yijiaduan111/KernelWeaver) project (MIT); the
upstream history, attribution and license are preserved.

This branch packages the memory + Wiki implementation. API credentials, model
weights, historical winning kernels, experimental RSI code and machine-specific
run artifacts are not included. The main search profile is `memory_wiki_sm86`.

## Requirements

- Python 3.10 for the pinned KernelBench integration.
- A PyTorch installation compatible with your GPU and driver for real benchmarks.
- A CUDA toolkit and C++ compiler for generated CUDA extensions.
- Access to a model/API of your choice, or separately downloaded local weights.
- MUSA (`torch_musa`) runs instead need a target-machine-verified
  torch + torch_musa + MUSA SDK stack and an external MUSA-aware evaluation
  checkout; a CUDA toolkit is not required for them. See
  [docs/MUSA_SETUP.md](docs/MUSA_SETUP.md).

The public hardware Wiki currently targets CUDA SM86 (for example, RTX A6000).
Use `main_memory_longterm` on other architectures until a suitable corpus is
provided and validated. Other backend interfaces do not imply tested NPU support.

## Installation

```bash
git clone --branch musa-port --recurse-submodules https://github.com/fqh220318/KernelWeaver_MUSA.git
cd KernelWeaver_MUSA
python -m pip install -e ".[benchmark,test]"
git -C KernelBench apply --check ../patches/kernelbench-compat.patch
git -C KernelBench apply ../patches/kernelbench-compat.patch
cp .env.example .env
```

The `benchmark` extra above targets CUDA and pins `torch>=2.7`. **On a MUSA
machine do not install it**: install the torch + torch_musa pair verified on
that machine first (do not let pip upgrade it), then run
`python -m pip install -e ".[musa,test]"`; the `musa` extra deliberately has no
torch dependency. Full steps and the evaluation-repo contract are in
[docs/MUSA_SETUP.md](docs/MUSA_SETUP.md).

Install a suitable PyTorch build first if your driver requires a particular
version. Configure your own key, endpoint and model in `.env`. Never commit it.
The `all_api` route sends Plan, Code, Debug and Search roles through the selected
provider. It does not require local cudaLLM weights.

KernelBench is pinned to `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`.
The [compatibility patch](patches/README.md) preserves index/mask dtypes and
provides opt-in bounded-memory correctness checking without relaxed tolerances.
If downloading a source ZIP, clone KernelBench into `KernelBench/`, check out
that commit, and apply the same patch. A ZIP does not include Git submodules.
The in-repo `KernelBench/` gitlink is the CUDA upstream fixed point and is not
used by `run-musa`.

## MUSA (`torch_musa`)

A MUSA run needs an external MUSA-aware evaluation checkout (for example a
`MUSA_Operator_Compliance` clone) that provides:

- `src/kernelbench/gpu.py` — the MUSA platform abstraction, and
- `musa_operator_eval/evaluator/run_task.py` — the official judge, required by
  `--judge run_task`.

Pass that checkout with `--kernelbench-root` (or `KERNELWEAVER_KERNELBENCH_ROOT`).
One resolved root is used for the builtin evaluator, the official judge and the
recorded `run_meta.eval_repo`; `--kernelbench-root` and `--judge-repo` may be
combined only when they name the same directory. A missing fork entry point, a
conflicting pair of roots, the in-repo CUDA `KernelBench/` gitlink and an
installed CPU/CUDA `kernelbench` package all fail closed instead of being
silently used.

```bash
KERNELWEAVER_KERNELBENCH_ROOT=/path/to/MUSA_Operator_Compliance \
python stark_cli.py run-musa --task-dir <task-package> \
  --kernelbench-root /path/to/MUSA_Operator_Compliance \
  --judge run_task --output-dir runs/musa_smoke
```

`run-musa` exits 0 when the command completed and the run record was saved; use
the `judge.passed` field in `run.json` to gate automation, or pass
`--require-judge-pass` together with `--judge run_task` to exit 2 unless this
run's official judge passed (the run record and judge evidence are written
first). Combining the flag with `--judge-static-only` is rejected because a
static-only pass is not a hardware or full-correctness pass. See
[docs/MUSA_SETUP.md](docs/MUSA_SETUP.md).

CPU/unit tests are not MUSA hardware validation; see the evidence boundary in
[docs/MUSA_SETUP.md](docs/MUSA_SETUP.md).

## CPU smoke test

No API key, GPU or model download is needed:

```bash
python stark_cli.py run-demo --task square_list --experiment quick   --provider mock --route-config all_mock --search-config memory_wiki_sm86   --max-attempts 2 --output-dir runs/demo_memory
python scripts/audit_public_wiki.py
```

## Generate and evaluate kernels

One task:

```bash
CUDA_VISIBLE_DEVICES=0 python stark_cli.py run-kernelbench   --experiment main --level 1 --problem-id 25 --backend cuda   --provider openai-compatible --route-config all_api   --search-config memory_wiki_sm86 --output-dir runs/memory_wiki_single
```

The representative 15-task development set:

```bash
CUDA_VISIBLE_DEVICES=0 python stark_cli.py run-kernelbench-batch   --experiment main --task-config main_l1_15 --backend cuda   --provider openai-compatible --route-config all_api   --search-config memory_wiki_sm86 --output-dir runs/memory_wiki_15
```

Select `--provider claude-compatible` for a native Claude-compatible endpoint,
`--provider micu-compatible` for the optional MicuAPI configuration, or
`--route-config codeagent_cudallm` for separately configured local code generation.
Set the model available to your own account through the corresponding environment
variables. Generated programs execute real code. See [SECURITY.md](SECURITY.md).

Each search uses five candidate attempts by default. Override with
`--max-attempts`. Start each independent experiment in a fresh output directory.
The batch reads/writes its own `long_term_memory.json` across ordered tasks.

For a detached run, use the same arguments with `scripts/run_batch.sh --detach`.
Store credentials in a private `.env` or use `--env-file`. Launcher scripts retain
non-secret settings only. `tmux` is required for detached launch.

## How memory is organized

| Component | Role |
| --- | --- |
| Short-term tree memory | Current/root/related programs, measured feedback and leaderboard inside one task |
| Long-term experience | Advisory successes and failures from earlier tasks in the same run |
| Public Wiki | Read-only source-linked operator and SM86 architecture guidance |

The public Wiki uses operator API structure, not benchmark IDs or stored answers.
It is validated against a checked-in SHA256 lock. Empirical journal entries are
not automatically promoted into it. Details and ablation profiles are in
[docs/memory_wiki.md](docs/memory_wiki.md).

## Validation

```bash
PYTHONPATH="$PWD/KernelBench/src" python -m unittest discover -s tests
python scripts/audit_public_wiki.py
python scripts/check_release.py
```

Tests use mocked providers or CPU fixtures. Real API/GPU experiments are separate.
This release makes no new speedup claim. Historical reports in
`docs/experiment_reports/` describe earlier configurations and should not be
attributed to this combined profile. The Wiki was assembled after inspecting
existing development tasks; unseen-task generalization requires a separately
frozen evaluation set. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Layout

```text
src/                 agents, tree/context, experience, Wiki and evaluators
configs/             API routes, search budgets, task and runtime settings
knowledge/           frozen public-source Wiki and provenance records
patches/             explicit compatibility patch for the pinned KernelBench
scripts/             launchers, Wiki audit and public-checkout checks
tests/               CPU/unit regression checks
docs/                architecture, usage and historical reports
KernelBench/         upstream dependency as a pinned Git submodule
```

## License

Project code is MIT licensed. Third-party components retain their original
licenses. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
