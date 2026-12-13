# Frozen public-source MUSA Wiki

This corpus contains project-authored summaries of primary MUSA documentation,
general operator contracts, mp_22 architecture constraints and explicit fallback
guidance. It contains no historical winning kernels, task identities, fixed task
shapes or benchmark performance results. Source links, revisions and excerpt
SHA256 values are recorded in frontmatter.

- `sources/`: verbatim excerpts of primary MUSA documentation with URL, revision
  and excerpt SHA256.
- `wiki/operators/`: operator contracts and conditional guidance for the families
  used by the frozen fifteen-task sample.
- `wiki/hardware/`: mp_22 target constraints.
- `wiki/contracts/`: explicit fallback for uncovered operator families.
- `data/`: operator-family and alias mapping, plus the mp_22 evidence record.
- `corpus.lock.json`: SHA256 lock for runtime content and retrieval data.

Retrieval uses operator API structure rather than task identifiers, fixed shapes
or outcomes. A `reviewed` source label does not certify a generated kernel or a
performance gain. The corpus was assembled after development-set inspection, so
a new frozen holdout is needed for prospective generalization claims.

## Provenance and architecture evidence

Target: `backend: musa`, `architectures: [mp_22]`, `knowledge_scope:
public_general`. The architecture mapping was checked on 2026-12-11:

- Device: `musaInfo` reports `Name: MTT S4000`, `warpSize: 128`,
  `multiProcessorCount: 56`, `sharedMemPerBlock: 72.00 KB`.
- `torch 2.2.0` + `torch_musa 1.3.0+81caf0a`:
  `torch.musa.get_device_properties(0)` reports `MTT S4000`, `major=2`,
  `minor=2`, capability `(2, 2)`, `multi_processor_count=56`.
- Public documentation: `CV-CUDA_musa` release `v0.16.0-musa-public`,
  `docs/musa/musa.md`, states the validated offload architecture is `mp_22` for
  S4000 (`mp_31` for S5000). See `sources/source-mthreads-musa-porting.md`.
- Runtime compile target: `torch_musa.utils.musa_extension._get_musa_arch()`
  returned `22`. The official judge KB `src/kernelbench/extension.py`
  `runtime_fingerprint()` builds `device_arch = mp_{N}` from that value and
  includes it in the extension cache key; the task lead verified on 2026-12-11
  that `runtime_fingerprint().device_arch == "mp_22"`. Campaign builds therefore
  target `mp_22` explicitly and do not depend on a compiler default.
- Manual `mcc` probe (auxiliary): `mcc -mtgpu --offload-arch=mp_22 -c` exits 0
  and the object embeds `musa-mtgpu-mt-musa--mp_22`. The same command without
  `--offload-arch` produced a multi-architecture object embedding both `mp_21`
  and `mp_22` (`strings` on the object), so standalone/manual builds must pass
  the architecture explicitly; only the campaign path is pinned to `mp_22` by
  the runtime fingerprint.
- SDK compatibility boundary: the cited programming guide is 4.3.x, the local
  toolkit is 3.1.0 (`mcc 3.1.0`, driver query
  `20241025 release kuae1.3.0_musa3.1.0`), and the porting note validated
  5.1.0. Only version-independent general guidance was retained; item-by-item
  API/behavior compatibility between these versions was **not** verified, and
  no hardware correctness or performance claim is made.
- The older CUDA/SM86 corpus uses the same mechanism: a frozen corpus path plus
  a matching `operator_memory_target_arch` in `configs/search`. MUSA profiles
  must pair `knowledge/musa_wiki_public` with `operator_memory_target_arch:
  mp_22`; `scripts/audit_musa_wiki.py` and `tests/test_musa_wiki.py` assert that
  pairing when such a profile exists.
- The pinned MUSA prefixes are also present in the shared
  `src/knowledge/public_wiki.py` source allow-list, so
  `PublicKernelWiki("knowledge/musa_wiki_public", target_arch="mp_22")` loads
  this corpus directly. `scripts/audit_musa_wiki.py` adds the stricter
  MUSA-only checks on top of the shared audit.

## Checks

From the repository root:

```bash
python scripts/audit_musa_wiki.py                 # strict audit + lock check
python scripts/audit_musa_wiki.py --freeze        # explicit re-freeze after review
python scripts/musa_wiki_coverage.py --sample reports/2026-12-06_KW-KBM-15K5_sample.json \
  --kb-root /root/KernelBench-8d03771/KernelBench
python -m unittest discover -s tests -p 'test_musa_wiki.py' -v
```

Coverage is retrieval coverage only, not correctness or speed. The coverage
tool uses the actual `KernelBenchLoader` with `backend="musa"` and verifies every
loaded reference source against the frozen sample's `source_sha256`. Do not
re-freeze merely to bypass an unexpected integrity error.
