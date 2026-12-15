# Restructure gaps

This file is not part of the runtime lock. It records content that could not be
mapped to the upstream 13-source structure without inventing a source or a
contract. Each item states what is missing, why, current handling and the
recommendation for user adjudication.

1. **`data/architectures.yaml` removed.** Upstream has no architecture data file.
   The mp_22 evidence chain (device query, capability, runtime fingerprint, mcc
   probe) now lives in `README.md`; `wiki/hardware/mp_22.md` points at that
   provenance instead of a data record. The mapping rests on the local device
   query and the official judge fingerprint alone. Recommendation: keep README
   as the canonical evidence note, or add a non-runtime design note if the
   evidence must be machine-readable.

2. **muDNN operator-level guidance is missing.** The 13-source upstream mapping
   has three MUSA-document slots; this restructure uses Chapter05 (execution,
   synchronization and the warp prefix-sum example), Chapter09
   (memory/reduction/GEMM) and Chapter07 (muBLAS).
   Chapter10 (framework integration of muDNN) was not included because adding it
   would make 14 MUSA sources and break the one-to-one 13-source mapping.
   Current handling: pages use public memory/reduction/GEMM guidance; no claim
   is made about muDNN support for a specific operator. Recommendation: decide
   whether a 14th `source-musa-mudnn` record is acceptable.

3. **RMSNorm contract absent from PyTorch 2.2.0.** The pinned
   `torch/nn/modules/normalization.py` in v2.2.0 contains LayerNorm and GroupNorm
   but no RMSNorm, and the functional surface does not expose `rms_norm`.
   Current handling: `wiki/operators/rmsnorm.md` is marked `inferred`, uses the
   general root-mean-square definition and the public MUSA reduction guidance,
   and cites the normalization source only as related context. Recommendation:
   allow a later PyTorch version for RMSNorm or keep the page inferred.

4. **No MUSA-specific attention implementation document found.** The public
   MUSA programming guide does not document SDPA or a fused attention kernel.
   Current handling: the contract comes from a contiguous PyTorch 2.2.0 excerpt
   (arguments, return and shape legend); the algorithm source is arXiv
   2205.14135v1; MUSA mapping is marked inferred. No architecture-specific
   tuning parameters are imported from the paper. Recommendation: confirm
   whether MUSA SDPA/attention documentation exists outside the cited sources.

5. **No MUSA-specific block-level scan document found.** The MUSA programming
   guide section 5.2.8.3.2 supplies a warp prefix-sum example, but its
   hard-coded subgroup and lane mask have not been validated for mp_22
   (installed device warpSize 128). It does not document a block-level scan,
   scanned block totals or a carry-propagation scheme. Current handling: `wiki/operators/scan.md` combines that warp
   primitive with the PyTorch cumulative-operation contract and the public MUSA
   synchronization guidance; the larger-domain decomposition is inferred and
   the page is marked `inferred`. Recommendation: add a MUSA block-scan source
   if one is published.

6. **No MUSA-specific cross-entropy or softmax implementation documents found.**
   Current handling: contracts come from PyTorch 2.2.0 sources; MUSA mapping
   uses the public reduction/memory guidance and is marked inferred where the
   mapping is not source-reported. Recommendation: add MUSA operator-library
   documentation if available.

7. **No MUSA-specific normalization kernels documented.** BatchNorm, LayerNorm,
   GroupNorm and RMSNorm pages map the public reduction and pointwise guidance to
   the operator domains and are marked inferred. Recommendation: confirm whether
   muDNN or another public MUSA document specifies these operators.

8. **No MUSA-specific transposed-convolution document found.** The page derives
   a gather/scatter mapping from the public GEMM and memory guidance and marks
   it inferred. The PyTorch 2.2.0 transposed-convolution docstring interleaves
   backend-specific notes between its introduction and its argument section, so
   the verbatim source record keeps the contiguous Conv2d contract and the
   transposed-convolution argument/output-extent details are inferred from the
   operator relationship. Recommendation: add a MUSA convolution source if
   available.

9. **`torch.softmax` documentation is an alias note in the pinned source.** The
   functional implementation details are in the functional module; the page
   combines the alias note with the activation contract and public MUSA
   reduction guidance. Recommendation: use a generated PyTorch docs page if a
   fuller verbatim softmax contract is required.

10. **Verbatim records are excerpts, not full documents.** Each `sha256` covers
    the stored excerpt only. The URL and revision pin the primary source so a
    reviewer can re-fetch and compare. Recommendation: archive full documents
    outside the runtime corpus if long-term reproducibility requires it.

11. **No hardware validation.** All mapping statements are documentation-level;
    no MUSA correctness or performance measurement was performed for this
    restructure. `hardware_pending` remains the evidence status.

12. **No MUSA-specific pooling document found.** The MaxPool and AvgPool pages
    use the pinned PyTorch 2.2.0 pooling contracts and the public MUSA
    memory/coalescing guidance. Their MUSA mapping is inferred and no claim is
    made about a library-level pooling kernel. Recommendation: add a MUSA
    pooling source if one is published.
