# Memory and Wiki configuration

The public-Wiki profiles combine three separate channels.

| Channel | Lifetime | Contents | Writes |
| --- | --- | --- | --- |
| Short-term memory | One task search | Tree nodes, parent/current/root programs, related candidates, failures and leaderboard | Search loop |
| Long-term experience | One run directory | Compact measured successes and failures, implementation scope and advisory lessons | `long_term_memory.json` |
| Public Wiki | Frozen release | Operator contracts, general implementation guidance, architecture limits and source records | Explicit review and freeze only |

The journal starts empty in a fresh output directory. A batch shares it across
its ordered tasks. Reusing an output directory can reuse experience and must be
reported. Journal records do not become Wiki facts automatically. The current
journal is not protected against simultaneous independent writers, so parallel
experiments must use separate output directories.

Wiki retrieval identifies operator APIs and import aliases in the reference
program. It does not match problem IDs, task titles, fixed shapes or outcomes.
Unknown operators get a clearly marked general fallback, and a task whose backend
does not match the corpus receives no pages. The corpora were assembled after
development-set inspection, so neither release establishes unseen-task
generalization or an unbiased performance gain.

Pages identify their sources and each corpus has a SHA256 lock. A valid lock
proves file consistency, not factual correctness or kernel speed. Source review
and actual candidate correctness/performance evaluation remain necessary.

## Profiles

| Search profile | Short-term context | Journal | Public Wiki |
| --- | --- | --- | --- |
| `main_memory_off` | Reduced to current/root context | Off | Off |
| `main_memory_on` | On | Off | Off |
| `main_memory_longterm` | On | On | Off |
| `main_memory_public_wiki_sm86` | On | Off | On (CUDA corpus, sm86) |
| `memory_wiki_sm86` | On | On | On (CUDA corpus, sm86) |
| `main_memory_wiki_musa` (B) | On | Off | On (MUSA corpus, mp_22) |
| `memory_wiki_musa` (D) | On | On | On (MUSA corpus, mp_22) |

`main_memory_off` removes related-node and leaderboard context, but retains the
current program and root needed to generate a candidate. It is not a claim that
the entire optimizer is stateless. Every profile uses the same five-candidate
budget. Override it explicitly with `--max-attempts` when needed.

The public-only Wiki profile deliberately prohibits a cross-task journal.
The combined profile uses `operator_memory_public_corpus: true` with
`operator_memory_public_only: false`: the **Wiki** still comes only from the
frozen public corpus while empirical experience remains a separate channel.

## Dual-corpus policy (CUDA/SM86 and MUSA/mp_22)

Two frozen corpora are checked in and must not be mixed:

| Corpus | Backend | Target arch | Profiles |
| --- | --- | --- | --- |
| `knowledge/kernelwiki_public` | `cuda` | `sm86` | `main_memory_public_wiki_sm86`, `memory_wiki_sm86` |
| `knowledge/musa_wiki_public` | `musa` | `mp_22` | `main_memory_wiki_musa` (B), `memory_wiki_musa` (D) |

- Each profile's `operator_memory_target_arch` must equal the `architectures`
  value in its corpus `index.yaml`; `scripts/audit_musa_wiki.py` and
  `tests/test_musa_wiki.py` enforce the MUSA pairing when a MUSA profile exists.
- Retrieval is backend-gated: a MUSA task retrieves from the MUSA corpus only,
  a CUDA task from the CUDA corpus only, and a task whose backend does not match
  receives zero Wiki pages. Guidance is never relabelled across architectures.
- Both corpora use the same frozen-manifest format (`corpus.lock.json`) and
  separate source audits: `scripts/audit_public_wiki.py` for CUDA/SM86 and
  `scripts/audit_musa_wiki.py` for MUSA/mp_22. Any edit requires an explicit
  `--freeze` after review.
- The MUSA target is `mp_22`: device `MTT S4000`, torch_musa capability
  `(2, 2)`, and the official judge runtime fingerprint `device_arch = mp_22`.
  The corpus README records the full evidence chain and the SDK version
  boundary (guide 4.3.x, local toolkit 3.1.0).

## Inspecting and extending knowledge

```bash
python scripts/audit_public_wiki.py
python scripts/audit_public_wiki.py --manifest configs/tasks/main_l1_15.yaml \
  --report runs/wiki_coverage.json

python scripts/audit_musa_wiki.py --check
python scripts/audit_musa_wiki.py --check --wiki /tmp/musa_wiki_public_copy
python scripts/musa_wiki_coverage.py \
  --sample reports/2026-12-06_KW-KBM-15K5_sample.json \
  --kb-root /root/KernelBench-8d03771/KernelBench
```

The coverage commands read benchmark sources and retrieve pages without an API
request or GPU execution. Coverage is not correctness or performance.
After reviewing a deliberate edit, run the matching audit with `--freeze` and
commit the content and lock together. Do not re-freeze merely to bypass an
unexpected integrity error.

This branch excludes task-mined Wiki pages, historical winning kernels and RSI
knowledge/policy evolution. Optional profiling hooks remain disabled in the
combined profile. No new GPU benchmark result is claimed by the release cleanup.
