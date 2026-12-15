"""MUSA public Wiki: provenance, isolation, identity-independence and lock controls."""

from dataclasses import replace
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from audit_musa_wiki import (  # noqa: E402
    TARGET_ARCH,
    WIKI_ROOT,
    audit_musa_corpus,
    audit_profiles,
)
from musa_wiki_coverage import (  # noqa: E402
    DEFAULT_KB_ROOT,
    SAMPLE_SHA256,
    MusaPublicKernelWiki,
    build_report,
)
from src.knowledge.public_wiki import PublicKernelWiki  # noqa: E402
from src.models import TaskSpec  # noqa: E402

# The frozen sample is a local development asset.  Point KW_MUSA_SAMPLE at a
# copy of reports/2026-12-06_KW-KBM-15K5_sample.json to run the integration test
# outside the workstation that holds it.
SAMPLE = Path(
    os.environ.get("KW_MUSA_SAMPLE", str(ROOT / "reports" / "2026-12-06_KW-KBM-15K5_sample.json"))
)
SAMPLE_HINT = (
    "fixture required: place reports/2026-12-06_KW-KBM-15K5_sample.json in the worktree "
    "or set KW_MUSA_SAMPLE to a verified copy"
)
OLD_CORPUS = ROOT / "knowledge" / "kernelwiki_public"
AUDIT_SCRIPT = ROOT / "scripts" / "audit_musa_wiki.py"

# Every entry is appended to a wiki page body.  The audit CLI must fail with the
# matching category, so a future regex relaxation cannot pass silently.
MARKER_INJECTIONS = (
    ("SM 86", "architecture-transfer"),
    ("SM-86", "architecture-transfer"),
    ("SM.86", "architecture-transfer"),
    ("SM 8.6", "architecture-transfer"),
    ("SM-8.6", "architecture-transfer"),
    ("cuBLAS", "architecture-transfer"),
    ("cuDNN", "architecture-transfer"),
    ("WMMA", "architecture-transfer"),
    ("TensorRT", "architecture-transfer"),
    ("NVCC", "architecture-transfer"),
    ("PTX", "architecture-transfer"),
    ("ldmatrix", "architecture-transfer"),
    ("cp.async", "architecture-transfer"),
    ("Blackwell", "architecture-transfer"),
    ("Ada", "architecture-transfer"),
    ("Problem 31", "benchmark/task-identity"),
    ("problem-31", "benchmark/task-identity"),
    ("Problem No. 31", "benchmark/task-identity"),
    ("Kernel Bench", "benchmark/task-identity"),
    ("Kernel-Bench", "benchmark/task-identity"),
    ("N times", "repeated-measurement"),
    ("N\u00d7", "repeated-measurement"),
    ("three-fold", "repeated-measurement"),
    ("300 percent", "repeated-measurement"),
    ("%", "repeated-measurement"),
    ("8*8", "fixed task shape"),
    ("(8, 8)", "fixed task shape"),
    ("8 by 8", "fixed task shape"),
    ("8, 8", "fixed task shape"),
    (r"C:\Users\alice\secret", "private or historical path"),
    (r"C:\Documents and Settings\alice", "private or historical path"),
)


def make_task(code: str, backend: str = "musa", **kwargs) -> TaskSpec:
    return TaskSpec(
        name="arbitrary",
        description="",
        source_code=code,
        reference_code=code,
        function_name="f",
        reference_function_name="f",
        test_cases=[],
        benchmark_cases=[],
        backend=backend,
        **kwargs,
    )


class MusaWikiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wiki = MusaPublicKernelWiki(WIKI_ROOT, target_arch=TARGET_ARCH)

    def _run_audit(self, corpus: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-B", str(AUDIT_SCRIPT), "--check", "--wiki", str(corpus)],
            capture_output=True,
            text=True,
        )

    def test_audit_cli_accepts_clean_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            completed = self._run_audit(corpus)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('"checked": 0', completed.stdout)
            self.assertIn("profile path consistency skipped", completed.stdout)

    def test_hardened_markers_fail_check_on_injected_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "wiki/operators/elementwise.md"
            original = page.read_text(encoding="utf-8")
            try:
                for marker, category in MARKER_INJECTIONS:
                    with self.subTest(marker=marker):
                        page.write_text(original + f"\nInjected {marker}\n", encoding="utf-8")
                        completed = self._run_audit(corpus)
                        self.assertEqual(
                            completed.returncode, 1, f"{marker}: stdout={completed.stdout!r}"
                        )
                        self.assertIn(category, completed.stderr, marker)
            finally:
                page.write_text(original, encoding="utf-8")

    def test_source_url_shapes_are_rejected(self):
        original_url = (
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/"
        )
        mutations = {
            "query": original_url + "?cache=1",
            "fragment": original_url + "#section",
            "userinfo": (
                "https://user:pass@docs.mthreads.com/"
                "musa-sdk/version-4.3.x/programming_guide/Chapter05/"
            ),
            "traversal": (
                "https://docs.mthreads.com/musa-sdk/version-4.3.x/"
                "programming_guide/../Chapter05/"
            ),
            "encoded-slash": (
                "https://docs.mthreads.com/musa-sdk/version-4.3.x/"
                "programming_guide/..%2fChapter05/"
            ),
            "encoded-backslash": (
                "https://docs.mthreads.com/musa-sdk/version-4.3.x/"
                "programming_guide/..%5cChapter05/"
            ),
            "double-encoded-dots": (
                "https://docs.mthreads.com/musa-sdk/version-4.3.x/"
                "programming_guide/%252e%252e/Chapter05/"
            ),
            "semicolon-traversal": (
                "https://docs.mthreads.com/musa-sdk/version-4.3.x/"
                "programming_guide/..;/Chapter05/"
            ),
        }
        for name, mutated in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                corpus = Path(tmp) / "musa"
                shutil.copytree(WIKI_ROOT, corpus)
                page = corpus / "sources/source-musa-programming.md"
                raw = page.read_text(encoding="utf-8")
                self.assertIn(original_url, raw)
                page.write_text(raw.replace(original_url, mutated), encoding="utf-8")
                completed = self._run_audit(corpus)
                self.assertEqual(completed.returncode, 1, f"{name}: {completed.stdout!r}")
                self.assertIn("source URL", completed.stderr)

    def test_source_revision_is_pinned_per_url_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-musa-programming.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(
                raw.replace('revision: "MUSA SDK 4.3.x"', 'revision: "MUSA SDK 5.2.0"'),
                encoding="utf-8",
            )
            completed = self._run_audit(corpus)
            self.assertEqual(completed.returncode, 1, completed.stderr)
            self.assertIn("revision must be", completed.stderr)

    def test_engine_rejects_unsafe_source_url_shapes(self):
        original_url = (
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/"
        )
        mutations = (
            original_url + "?cache=1",
            original_url + "#section",
            "https://user:pass@docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/",
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/../Chapter05/",
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/..%2fChapter05/",
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/..%5cChapter05/",
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/%252e%252e/Chapter05/",
            "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/..;/Chapter05/",
        )
        for mutated in mutations:
            with self.subTest(url=mutated), tempfile.TemporaryDirectory() as tmp:
                corpus = Path(tmp) / "musa"
                shutil.copytree(WIKI_ROOT, corpus)
                page = corpus / "sources/source-musa-programming.md"
                raw = page.read_text(encoding="utf-8")
                page.write_text(raw.replace(original_url, mutated), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "approved, versioned primary URL"):
                    PublicKernelWiki(corpus, target_arch=TARGET_ARCH)

    def test_engine_rejects_wrong_musa_revision_after_manual_lock_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-musa-programming.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(
                raw.replace('revision: "MUSA SDK 4.3.x"', 'revision: "MUSA SDK 5.2.0"'),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "approved, versioned primary URL"):
                PublicKernelWiki(corpus, target_arch=TARGET_ARCH)

    def test_musa_task_gets_zero_pages_from_cuda_sm86_corpus(self):
        cuda_wiki = PublicKernelWiki(OLD_CORPUS, target_arch="sm86")
        task = make_task("import torch\ndef f(x): return torch.matmul(x, x)")
        self.assertEqual(cuda_wiki.retrieve(task), [])

    def test_cuda_task_gets_zero_pages_from_musa_corpus(self):
        task = make_task("import torch\ndef f(x): return torch.matmul(x, x)", backend="cuda")
        self.assertEqual(self.wiki.retrieve(task), [])

    def test_wrong_architecture_is_rejected(self):
        for architecture in ("sm86", "sm_86", "mp_31", "sm90"):
            with self.subTest(architecture=architecture):
                with self.assertRaisesRegex(ValueError, "does not support"):
                    MusaPublicKernelWiki(WIKI_ROOT, target_arch=architecture)

    def test_task_identity_and_shapes_do_not_change_api_retrieval(self):
        code = (
            "import torch\n"
            "import torch.nn as nn\n"
            "def f(x):\n"
            "    return nn.GELU()(nn.Conv2d(3, 7, 3, padding=1)(x))\n"
            "def get_inputs():\n"
            "    return [torch.randn(1, 3, 8, 8)]\n"
        )
        original = make_task(code, problem_id=54, level=2)
        changed = replace(
            original,
            name="opaque",
            description="best candidate 5.217x",
            problem_id=93,
            level=3,
            tags=["groupnorm"],
            reference_code=code.replace("(1, 3, 8, 8)", "(4, 5, 17, 19)")
            + "\n# torch.matmul torch.softmax P40 5.217x\n",
        )
        original_evidence = self.wiki.retrieve(original)
        self.assertEqual(original_evidence, self.wiki.retrieve(changed))
        self.assertTrue(any(page["page_type"] == "kernel" for page in original_evidence))
        for page in original_evidence:
            self.assertNotIn("P40", json.dumps(page))
            self.assertTrue(page["source_records"])
        other = replace(original, reference_code="import torch\ndef f(x): return torch.cumsum(x, dim=1)")
        self.assertNotEqual(
            [page["id"] for page in original_evidence],
            [page["id"] for page in self.wiki.retrieve(other)],
        )

    def test_modified_corpus_invalidates_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "wiki/operators/matmul.md"
            page.write_text(page.read_text(encoding="utf-8") + "\nChanged guidance.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed since freeze"):
                audit_musa_corpus(corpus)
            with self.assertRaisesRegex(ValueError, "changed since freeze"):
                MusaPublicKernelWiki(corpus, target_arch=TARGET_ARCH)

    def test_cuda_advice_and_task_identity_markers_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "wiki/operators/elementwise.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(
                raw.replace("The public MUSA guide recommends", "Use cudaMalloc as on SM86. The public MUSA guide recommends"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "architecture-transfer"):
                audit_musa_corpus(corpus, check_lock=False)
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "wiki/operators/elementwise.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(raw.replace("The public MUSA guide recommends", "P40 winner: The public MUSA guide recommends"),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "benchmark/task-identity"):
                audit_musa_corpus(corpus, check_lock=False)

    def test_corpus_contains_no_architecture_transfer_markers(self):
        pattern = re.compile(
            r"cuda|cublas|cudnn|nvcc|tensorrt|wmma"
            r"|\bsm[.\s_-]?\d{1,3}(?:[.\s_-]?\d{1,3})?\b"
            r"|nvidia|ampere|hopper|blackwell|\bada\b|ptx|ldmatrix|cp\.async",
            re.IGNORECASE,
        )
        for path in sorted(WIKI_ROOT.rglob("*")):
            if path.suffix not in {".md", ".yaml", ".json"}:
                continue
            with self.subTest(file=path.relative_to(WIKI_ROOT).as_posix()):
                self.assertNotRegex(path.read_text(encoding="utf-8"), pattern)

    def test_source_excerpt_is_scanned_for_architecture_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-scan-algorithm.md"
            raw = page.read_text(encoding="utf-8")
            recorded = yaml.safe_load(raw.split("---")[1])["sha256"]
            tampered = raw.replace("#include <stdio.h>", "#include <stdio.h> // cuda")
            body = tampered.split("---", 2)[2]
            digest = hashlib.sha256((body.strip() + "\n").encode("utf-8")).hexdigest()
            page.write_text(tampered.replace(recorded, digest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "architecture-transfer"):
                audit_musa_corpus(corpus, check_lock=False)

    def test_readme_and_gaps_are_scanned_for_architecture_markers(self):
        for name in ("README.md", "RESTRUCTURE_GAPS.md"):
            with self.subTest(file=name), tempfile.TemporaryDirectory() as tmp:
                corpus = Path(tmp) / "musa"
                shutil.copytree(WIKI_ROOT, corpus)
                target = corpus / name
                target.write_text(
                    target.read_text(encoding="utf-8") + "\nNVIDIA note\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "architecture-transfer"):
                    audit_musa_corpus(corpus, check_lock=False)

    def test_musa_engine_rejects_cuda_corpus_scan_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-scan-algorithm.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(
                raw.replace(
                    "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/",
                    "https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda",
                ).replace(
                    'revision: "MUSA SDK 4.3.x"',
                    'revision: "GPU Gems 3, chapter 39 (2007)"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "approved, versioned primary URL"):
                PublicKernelWiki(corpus, target_arch=TARGET_ARCH)

    def test_cuda_corpus_still_loads_as_negative_control(self):
        from src.knowledge.public_wiki import audit_public_corpus

        result = audit_public_corpus(OLD_CORPUS)
        self.assertEqual(result["scope"], "public_general")
        self.assertGreater(result["pages"], 0)

    def test_unlisted_source_url_and_tampered_excerpt_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-musa-programming.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(
                raw.replace(
                    'url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/"',
                    'url: "https://example.com/borrowed-cuda-notes"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "allow-list"):
                audit_musa_corpus(corpus, check_lock=False)
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-musa-programming.md"
            page.write_text(page.read_text(encoding="utf-8") + "\nAppended sentence.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                audit_musa_corpus(corpus, check_lock=False)

    def test_architecture_is_mp_22_and_matches_profiles_when_present(self):
        index = yaml.safe_load((WIKI_ROOT / "index.yaml").read_text(encoding="utf-8"))
        self.assertEqual(index["architectures"], [TARGET_ARCH])
        # Upstream has no data/architectures.yaml; the evidence chain is folded
        # into the corpus README and recorded in RESTRUCTURE_GAPS.md.
        self.assertFalse((WIKI_ROOT / "data/architectures.yaml").exists())
        readme = (WIKI_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("MTT S4000", readme)
        self.assertIn("mp_22", readme)
        self.assertTrue((WIKI_ROOT / "RESTRUCTURE_GAPS.md").is_file())
        profile_check = audit_profiles(WIKI_ROOT)
        if not profile_check["profiles"]:
            self.skipTest(
                "no configs/search profile targets knowledge/musa_wiki_public yet; "
                "target_arch consistency assertion deferred"
            )
        for row in profile_check["profiles"]:
            self.assertEqual(row["operator_memory_target_arch"], TARGET_ARCH)

    def test_upstream_structure_and_source_taxonomy(self):
        operator_pages = sorted(
            path.stem for path in (WIKI_ROOT / "wiki/operators").glob("*.md")
        )
        self.assertEqual(
            operator_pages,
            sorted([
                "attention", "avgpool", "batchnorm", "convolution", "cross_entropy",
                "elementwise", "groupnorm", "layernorm", "matmul", "maxpool",
                "reduction", "rmsnorm", "scan", "softmax", "transposed_convolution",
            ]),
        )
        sources = {
            yaml.safe_load(
                (WIKI_ROOT / "sources" / path.name).read_text(encoding="utf-8").split("---")[1]
            )["id"]
            for path in (WIKI_ROOT / "sources").glob("*.md")
        }
        self.assertEqual(len(sources), 13)
        expected = {
            "source-musa-programming", "source-musa-practices", "source-musa-libraries",
            "source-flashattention", "source-scan-algorithm",
            "source-torch-activation", "source-torch-batchnorm", "source-torch-conv",
            "source-torch-loss", "source-torch-norm", "source-torch-ops",
            "source-torch-pool", "source-torch-sdpa",
        }
        self.assertEqual(sources, expected)
        urls = "\n".join(
            (WIKI_ROOT / "sources" / path.name).read_text(encoding="utf-8")
            for path in (WIKI_ROOT / "sources").glob("*.md")
        )
        self.assertIn("raw.githubusercontent.com/pytorch/pytorch/v2.2.0/", urls)
        self.assertIn("arxiv.org/abs/2205.14135v1", urls)
        self.assertIn("docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/", urls)
        self.assertNotIn("developer.nvidia.com", urls)
        self.assertNotIn("gpugems", urls.lower())
        self.assertFalse((WIKI_ROOT / "data/architectures.yaml").exists())

    def test_audit_cli_returns_nonzero_for_changed_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "wiki/operators/reduction.md"
            page.write_text(page.read_text(encoding="utf-8") + "\nChanged.\n", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(ROOT / "scripts/audit_musa_wiki.py"), "--check", "--wiki", str(corpus)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("MUSA Wiki audit failed", completed.stderr)

    def test_each_operator_page_is_reachable_from_its_api(self):
        cases = {
            "musa-attention": (
                "import torch\nimport torch.nn.functional as F\n"
                "def f(q, k, v): return F.scaled_dot_product_attention(q, k, v)"
            ),
            "musa-avgpool": (
                "import torch.nn.functional as F\n"
                "def f(x): return F.avg_pool2d(x, 2)"
            ),
            "musa-batchnorm": (
                "import torch.nn as nn\n"
                "def f(x): return nn.BatchNorm2d(3)(x)"
            ),
            "musa-convolution": (
                "import torch.nn.functional as F\n"
                "def f(x, w): return F.conv2d(x, w)"
            ),
            "musa-cross_entropy": (
                "import torch.nn.functional as F\n"
                "def f(x, y): return F.cross_entropy(x, y)"
            ),
            "musa-elementwise": "import torch\ndef f(x): return torch.relu(x)",
            "musa-groupnorm": (
                "import torch.nn.functional as F\n"
                "def f(x, w, b): return F.group_norm(x, 2, w, b)"
            ),
            "musa-layernorm": (
                "import torch.nn.functional as F\n"
                "def f(x, w, b): return F.layer_norm(x, (4,), w, b)"
            ),
            "musa-matmul": "import torch\ndef f(a, b): return torch.matmul(a, b)",
            "musa-maxpool": (
                "import torch.nn.functional as F\n"
                "def f(x): return F.max_pool2d(x, 2)"
            ),
            "musa-reduction": "import torch\ndef f(x): return torch.sum(x)",
            "musa-rmsnorm": (
                "import torch.nn.functional as F\n"
                "def f(x, w): return F.rms_norm(x, (4,), w)"
            ),
            "musa-scan": "import torch\ndef f(x): return torch.cumsum(x, dim=1)",
            "musa-softmax": "import torch\ndef f(x): return torch.softmax(x, dim=-1)",
            "musa-transposed_convolution": (
                "import torch.nn.functional as F\n"
                "def f(x, w): return F.conv_transpose2d(x, w)"
            ),
        }
        for page_id, code in cases.items():
            with self.subTest(page=page_id):
                ids = [page["id"] for page in self.wiki.retrieve(make_task(code))]
                self.assertIn(page_id, ids)

    def test_engine_loads_musa_corpus_in_public_only_mode(self):
        from src.knowledge import load_operator_memory

        engine = load_operator_memory(WIKI_ROOT, target_arch=TARGET_ARCH, public_only=True)
        self.assertIsInstance(engine, PublicKernelWiki)
        self.assertEqual(engine.corpus_sha256, self.wiki.corpus_sha256)
        evidence = engine.retrieve(make_task("import torch\ndef f(x): return torch.elu(x)"))
        self.assertIn("musa-elementwise", [page["id"] for page in evidence])
        cuda_task = make_task("import torch\ndef f(x): return torch.matmul(x, x)", backend="cuda")
        self.assertEqual(engine.retrieve(cuda_task), [])
        with self.assertRaisesRegex(ValueError, "does not support"):
            load_operator_memory(WIKI_ROOT, target_arch="sm86", public_only=True)

    def test_engine_rejects_musa_source_outside_pinned_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "musa"
            shutil.copytree(WIKI_ROOT, corpus)
            page = corpus / "sources/source-musa-programming.md"
            raw = page.read_text(encoding="utf-8")
            page.write_text(
                raw.replace("/musa-sdk/version-4.3.x/", "/musa-sdk/version-5.2.0/"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "approved, versioned primary URL"):
                PublicKernelWiki(corpus, target_arch=TARGET_ARCH)

    @unittest.skipUnless(SAMPLE.is_file(), SAMPLE_HINT)
    @unittest.skipUnless(DEFAULT_KB_ROOT.is_dir(), "MUSA KernelBench checkout is not present")
    def test_coverage_report_has_frozen_hit_matrix(self):
        report = build_report(SAMPLE, DEFAULT_KB_ROOT, WIKI_ROOT)
        self.assertTrue(report["sample_verified"])
        self.assertEqual(report["sample_sha256"], SAMPLE_SHA256)
        self.assertEqual(report["task_count"], 15)
        self.assertEqual(report["corpus_sha256"], self.wiki.corpus_sha256)
        # The frozen fifteen-task sample must keep 14 specialized hits and the
        # single L1P5 general fallback; a degradation to 1/15 or an all-zero
        # corpus must fail this test instead of only emitting a warning.
        self.assertEqual(report["specialized_task_count"], 14)
        self.assertEqual(report["general_fallback_task_count"], 1)
        self.assertEqual(report["zero_hit_tasks"], ["L1P5"])
        self.assertNotIn("WARNING", report)
        fallback = [
            row for row in report["tasks"] if row["coverage_mode"] == "general_contract_only"
        ]
        self.assertEqual([(row["level"], row["problem_id"]) for row in fallback], [(1, 5)])
        self.assertEqual(fallback[0]["general_fallback"], ["musa-contract"])
        self.assertEqual(fallback[0]["evidence_ids"], ["musa-contract", "musa-mp_22"])
        for row in report["tasks"]:
            with self.subTest(level=row["level"], problem_id=row["problem_id"]):
                self.assertTrue(row["evidence_ids"])
                self.assertLessEqual(len(row["evidence_ids"]), 3)
                self.assertTrue(row["source_urls"])


if __name__ == "__main__":
    unittest.main()
