# Frozen public-source MUSA Wiki

This corpus contains project-authored guidance derived from primary MUSA
documentation, PyTorch 2.2.0 API sources, the FlashAttention paper and a MUSA
programming-guide warp prefix-sum example. It contains no historical winning
kernels, task identities, fixed task shapes or benchmark performance results.
Source links, revisions and excerpt SHA256 values are recorded in frontmatter.

- `sources/`: 13 verbatim source records with URL, revision and excerpt SHA256.
- `wiki/operators/`: 15 operator contracts and conditional guidance.
- `wiki/hardware/`: mp_22 target constraints.
- `wiki/contracts/`: explicit fallback for unsupported operator families.
- `data/`: operator API and alias mapping (same schema as the upstream corpus).
- `corpus.lock.json`: SHA256 lock for runtime content and retrieval data.
- `RESTRUCTURE_GAPS.md`: source/contract gaps that need user adjudication.

The structure mirrors the upstream public documentation Wiki: 13 source records,
15 operator pages, one hardware page, one contract page and the same frontmatter
fields. `data/architectures.yaml` was removed to match upstream; the mp_22
evidence chain is folded into the provenance section below and noted in
`RESTRUCTURE_GAPS.md`.

## Provenance and architecture evidence

Target: `backend: musa`, `architectures: [mp_22]`, `knowledge_scope:
public_general`. The architecture mapping was checked on 2026-12-11:

- Device: `musaInfo` reports `Name: MTT S4000`, `warpSize: 128`,
  `multiProcessorCount: 56`, `sharedMemPerBlock: 72.00 KB`.
- `torch 2.2.0` + `torch_musa 1.3.0+81caf0a`:
  `torch.musa.get_device_properties(0)` reports `MTT S4000`, capability 2.2,
  `multi_processor_count=56` (raw properties `major=2`, `minor=2`).
- Runtime compile target: `torch_musa.utils.musa_extension._get_musa_arch()`
  returned `22`; the official judge `runtime_fingerprint()` builds
  `device_arch = mp_{N}` from it and includes the value in the extension cache
  key (Lead verified `runtime_fingerprint().device_arch == "mp_22"` on
  2026-12-11). Campaign builds therefore target `mp_22` explicitly.
- Manual `mcc` probe (auxiliary): `mcc -mtgpu --offload-arch=mp_22 -c` exits 0
  and the object embeds `mp_22`; the same command without `--offload-arch`
  produced a multi-architecture object embedding both `mp_21` and `mp_22`, so
  standalone/manual builds must pass the architecture explicitly.
- SDK compatibility boundary: the cited programming guide is 4.3.x, the local
  toolkit is 3.1.0 (`mcc 3.1.0`, driver query
  `20241025 release kuae1.3.0_musa3.1.0`). Only version-independent general
  guidance was retained; item-by-item API/behavior compatibility between these
  versions was not verified, and no hardware correctness or performance claim
  is made.

The `mp_22` mapping rests on the device query, the runtime fingerprint and the
official judge fingerprint above. It is not derived from a public
operator-implementation source, and it is not a performance claim.

## Checks

From the repository root:

```bash
python scripts/audit_musa_wiki.py                 # strict audit + lock check
python scripts/audit_musa_wiki.py --freeze        # explicit re-freeze after review
python scripts/musa_wiki_coverage.py --sample reports/2026-12-06_KW-KBM-15K5_sample.json \
  --kb-root /root/KernelBench-8d03771/KernelBench
python -m unittest discover -s tests -p 'test_musa_wiki.py' -v
```

Coverage is retrieval coverage only, not correctness or speed. The source
records are verbatim excerpts; `verbatim_doc: true` means the stored excerpt is
verbatim, not that the excerpt contains every sentence of the document. The
convolution and attention records store a single contiguous excerpt of their
pinned PyTorch file. The audit scans guidance, data, source excerpts, this
README and `RESTRUCTURE_GAPS.md` for architecture-transfer markers, and only the
pinned MUSA SDK, PyTorch 2.2.0 and arXiv source prefixes are accepted. See
`RESTRUCTURE_GAPS.md` for missing MUSA-specific operator documentation.
