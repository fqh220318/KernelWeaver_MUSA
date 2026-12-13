"""Contract tests for the frozen A/B/C/D MUSA memory profiles (command doc §2.1).

A ``main_memory_on``            short-term tree memory, no Wiki, no journal
B ``main_memory_wiki_musa``     short-term tree memory + frozen MUSA public Wiki
C ``main_memory_longterm``      short-term tree memory + writable experience journal
D ``memory_wiki_musa``          short-term memory + journal + frozen MUSA public Wiki

The four arms may differ only in the journal, operator-Wiki and optional-hook
switches.  Every search-budget field stays byte-for-byte identical so a later
comparison cannot be explained by a different sampling budget.
"""

from dataclasses import asdict
import argparse
from pathlib import Path
import tempfile
import unittest

import yaml

from src.cli import SEARCH_CHOICES, _build_config, _build_parser
from src.config import search_profile


ROOT = Path(__file__).resolve().parents[1]
MUSA_WIKI = "knowledge/musa_wiki_public"
MUSA_ARCH = "mp_22"
CORPUS_INDEX = ROOT / MUSA_WIKI / "index.yaml"

ARM_A = "main_memory_on"
ARM_B = "main_memory_wiki_musa"
ARM_C = "main_memory_longterm"
ARM_D = "memory_wiki_musa"
ARMS = (ARM_A, ARM_B, ARM_C, ARM_D)

# Search budget and sampling knobs shared by every arm.
SHARED_FIELDS = {
    "max_attempts": 5,
    "epsilon": 0.3,
    "root_child_limit": 5,
    "dead_branch_threshold": 3,
    "leaderboard_size": 2,
    "context_limit": 5,
    "plan_temperature": 0.0,
    "code_temperature": 0.0,
    "debug_temperature": 0.0,
    "timeout_seconds": 600,
    "max_retries": 3,
}

JOURNAL_FIELDS = {"long_term_memory_enabled", "long_term_memory_top_k", "long_term_memory_exploration_ratio"}
WIKI_FIELDS = {
    "operator_memory_enabled",
    "operator_memory_public_only",
    "operator_memory_public_corpus",
    "operator_memory_path",
    "operator_memory_target_arch",
    "operator_memory_experimental_page_ids",
}
HOOK_FIELDS = {"profile_feedback_enabled", "evidence_workflow_enabled", "local_tuning_enabled"}
TREATMENT_FIELDS = JOURNAL_FIELDS | WIKI_FIELDS | HOOK_FIELDS | {"description"}

# Frozen field sets; ``description`` is deliberately checked separately.
EXPECTED_PROFILE = {
    ARM_A: dict(SHARED_FIELDS),
    ARM_B: dict(
        SHARED_FIELDS,
        long_term_memory_enabled=False,
        operator_memory_enabled=True,
        operator_memory_public_only=True,
        operator_memory_path=MUSA_WIKI,
        operator_memory_target_arch=MUSA_ARCH,
    ),
    ARM_C: dict(
        SHARED_FIELDS,
        long_term_memory_enabled=True,
        long_term_memory_top_k=4,
        long_term_memory_exploration_ratio=0.0,
    ),
    ARM_D: dict(
        SHARED_FIELDS,
        long_term_memory_enabled=True,
        long_term_memory_top_k=4,
        long_term_memory_exploration_ratio=0.0,
        operator_memory_enabled=True,
        operator_memory_public_corpus=True,
        operator_memory_public_only=False,
        operator_memory_path=MUSA_WIKI,
        operator_memory_target_arch=MUSA_ARCH,
        operator_memory_experimental_page_ids=[],
        profile_feedback_enabled=False,
        evidence_workflow_enabled=False,
        local_tuning_enabled=False,
    ),
}

# StarkConfig fields expected to differ between arms.  Everything else must be
# identical, otherwise the arms differ in more than the frozen treatment.
TREATMENT_CONFIG_FIELDS = {
    "search_profile",
    "long_term_memory_enabled",
    "long_term_memory_path",
    "long_term_memory_top_k",
    "long_term_memory_exploration_ratio",
    "local_tuning_enabled",
    "local_tuning_max_attempts",
    "local_tuning_start_attempt",
    "profile_feedback_enabled",
    "profile_feedback_timeout_seconds",
    "evidence_workflow_enabled",
    "operator_memory_enabled",
    "operator_memory_public_only",
    "operator_memory_public_corpus",
    "operator_memory_path",
    "operator_memory_target_arch",
    "operator_memory_experimental_page_ids",
    "domain_wiki_enabled",
    "domain_wiki_path",
    "domain_wiki_target_arch",
    "domain_wiki_experimental_page_ids",
}


class MusaProfileContractTests(unittest.TestCase):
    def test_profiles_load_and_are_selectable(self):
        for name in ARMS:
            path = ROOT / "configs" / "search" / f"{name}.yaml"
            self.assertTrue(path.is_file(), f"missing frozen profile {path}")
            settings = search_profile(name)
            self.assertIsInstance(settings, dict)
            self.assertTrue(settings, f"{name} did not resolve through the search loader")
            self.assertIn(name, SEARCH_CHOICES)
        parser = _build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ARMS:
                args = parser.parse_args(
                    [
                        "run-demo",
                        "--task",
                        "square_list",
                        "--experiment",
                        "quick",
                        "--search-config",
                        name,
                        "--output-dir",
                        tmp,
                    ]
                )
                self.assertEqual(args.search_profile, name)

    def test_only_the_memory_channels_differ(self):
        loaded = {name: search_profile(name) for name in ARMS}
        for name, settings in loaded.items():
            self.assertIsInstance(settings.get("description"), str)
            self.assertTrue(settings["description"].strip(), f"{name} needs a description")
            self.assertEqual(
                {key: value for key, value in settings.items() if key != "description"},
                EXPECTED_PROFILE[name],
                f"{name} drifted from the frozen schema",
            )
        union = set().union(*(set(settings) for settings in loaded.values()))
        self.assertEqual(
            union - set(SHARED_FIELDS) - {"description"} - TREATMENT_FIELDS,
            set(),
            "a non-treatment field leaked into a memory arm",
        )
        for field, expected in SHARED_FIELDS.items():
            for name, settings in loaded.items():
                self.assertEqual(settings[field], expected, f"{name}:{field} must keep the frozen budget")

    def test_arm_b_is_wiki_only(self):
        settings = search_profile(ARM_B)
        self.assertFalse(settings["long_term_memory_enabled"])
        self.assertTrue(settings["operator_memory_enabled"])
        self.assertTrue(settings["operator_memory_public_only"])
        self.assertEqual(settings["operator_memory_path"], MUSA_WIKI)
        self.assertEqual(settings["operator_memory_target_arch"], MUSA_ARCH)
        self.assertNotIn("operator_memory_public_corpus", settings)

    def test_arm_c_is_journal_only(self):
        settings = search_profile(ARM_C)
        self.assertTrue(settings["long_term_memory_enabled"])
        self.assertEqual(settings["long_term_memory_top_k"], 4)
        self.assertEqual(settings["long_term_memory_exploration_ratio"], 0.0)
        self.assertNotIn("operator_memory_enabled", settings)
        self.assertNotIn("long_term_memory_path", settings)

    def test_arm_d_combines_b_and_c(self):
        settings = search_profile(ARM_D)
        self.assertTrue(settings["long_term_memory_enabled"])
        self.assertEqual(settings["long_term_memory_top_k"], 4)
        self.assertEqual(settings["long_term_memory_exploration_ratio"], 0.0)
        self.assertTrue(settings["operator_memory_enabled"])
        self.assertTrue(settings["operator_memory_public_corpus"])
        self.assertFalse(settings["operator_memory_public_only"])
        self.assertEqual(settings["operator_memory_path"], MUSA_WIKI)
        self.assertEqual(settings["operator_memory_target_arch"], MUSA_ARCH)
        self.assertEqual(settings["operator_memory_experimental_page_ids"], [])
        for hook in ("profile_feedback_enabled", "evidence_workflow_enabled", "local_tuning_enabled"):
            self.assertFalse(settings[hook], f"{hook} must stay off in the frozen arm")


class MusaProfileConfigWiringTests(unittest.TestCase):
    """``_build_config`` must map each arm onto StarkConfig without touching cli.py."""

    def _args(self, profile_name: str, output_dir: str) -> argparse.Namespace:
        parser = _build_parser()
        parsed = parser.parse_args(
            [
                "run-demo",
                "--task",
                "square_list",
                "--experiment",
                "quick",
                "--provider",
                "mock",
                "--route-config",
                "all_mock",
                "--search-config",
                profile_name,
                "--output-dir",
                output_dir,
            ]
        )
        # Explicit Namespace so the test never depends on parser internals.
        return argparse.Namespace(**vars(parsed))

    def _config(self, profile_name: str, output_dir: str):
        return _build_config(self._args(profile_name, output_dir), "quick")

    def test_build_config_maps_memory_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_a = self._config(ARM_A, tmp)
            self.assertFalse(config_a.operator_memory_enabled)
            self.assertIsNone(config_a.operator_memory_path)
            self.assertIsNone(config_a.operator_memory_target_arch)
            self.assertFalse(config_a.operator_memory_public_only)
            self.assertFalse(config_a.operator_memory_public_corpus)
            self.assertFalse(config_a.long_term_memory_enabled)
            self.assertIsNone(config_a.long_term_memory_path)
            self.assertEqual(config_a.max_attempts, 5)
            self.assertEqual(config_a.context_limit, 5)

            config_b = self._config(ARM_B, tmp)
            self.assertTrue(config_b.operator_memory_enabled)
            self.assertTrue(config_b.operator_memory_public_only)
            self.assertFalse(config_b.operator_memory_public_corpus)
            self.assertEqual(config_b.operator_memory_path, str((ROOT / MUSA_WIKI).resolve()))
            self.assertEqual(config_b.operator_memory_target_arch, MUSA_ARCH)
            self.assertFalse(config_b.long_term_memory_enabled)
            self.assertIsNone(config_b.long_term_memory_path)

            config_c = self._config(ARM_C, tmp)
            self.assertTrue(config_c.long_term_memory_enabled)
            self.assertEqual(config_c.long_term_memory_top_k, 4)
            self.assertEqual(config_c.long_term_memory_exploration_ratio, 0.0)
            self.assertEqual(Path(config_c.long_term_memory_path), Path(tmp) / "long_term_memory.json")
            self.assertFalse(config_c.operator_memory_enabled)
            self.assertIsNone(config_c.operator_memory_path)
            self.assertIsNone(config_c.operator_memory_target_arch)

            config_d = self._config(ARM_D, tmp)
            self.assertTrue(config_d.long_term_memory_enabled)
            self.assertEqual(config_d.long_term_memory_top_k, 4)
            self.assertEqual(config_d.long_term_memory_exploration_ratio, 0.0)
            self.assertEqual(Path(config_d.long_term_memory_path), Path(tmp) / "long_term_memory.json")
            self.assertTrue(config_d.operator_memory_enabled)
            self.assertTrue(config_d.operator_memory_public_corpus)
            self.assertFalse(config_d.operator_memory_public_only)
            self.assertEqual(config_d.operator_memory_path, str((ROOT / MUSA_WIKI).resolve()))
            self.assertEqual(config_d.operator_memory_target_arch, MUSA_ARCH)
            self.assertEqual(config_d.operator_memory_experimental_page_ids, [])
            self.assertFalse(config_d.profile_feedback_enabled)
            self.assertFalse(config_d.evidence_workflow_enabled)
            self.assertFalse(config_d.local_tuning_enabled)

    def test_public_only_arms_never_enable_the_journal(self):
        # Mirrors the guard in src/core/workflow.py (run_stark) without editing it.
        with tempfile.TemporaryDirectory() as tmp:
            for name in ARMS:
                config = self._config(name, tmp)
                self.assertFalse(
                    config.operator_memory_public_only and config.long_term_memory_enabled,
                    f"{name} would be rejected by run_stark's public-only guard",
                )
            self.assertTrue(self._config(ARM_D, tmp).operator_memory_public_corpus)

    def test_frozen_search_settings_survive_config_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshots = {}
            for name in ARMS:
                config = self._config(name, tmp)
                snapshots[name] = {
                    key: value for key, value in asdict(config).items() if key not in TREATMENT_CONFIG_FIELDS
                }
        for name in ARMS[1:]:
            self.assertEqual(snapshots[name], snapshots[ARM_A], f"{name} changed a frozen search setting")


class MusaWikiCorpusConsistencyTests(unittest.TestCase):
    def test_wiki_arms_target_arch_is_frozen_in_the_corpus_index(self):
        if not CORPUS_INDEX.is_file():
            self.skipTest(
                "knowledge/musa_wiki_public/index.yaml is not present yet (T2-wiki task-2); "
                "rerun once the frozen corpus lands"
            )
        index = yaml.safe_load(CORPUS_INDEX.read_text(encoding="utf-8"))
        self.assertIsInstance(index, dict, "corpus index must be a YAML mapping")
        self.assertEqual(index.get("backend"), "musa")
        architectures = [str(item) for item in index.get("architectures") or []]
        for name in (ARM_B, ARM_D):
            settings = search_profile(name)
            self.assertEqual(settings["operator_memory_path"], MUSA_WIKI)
            self.assertIn(
                settings["operator_memory_target_arch"],
                architectures,
                f"{name} target_arch must be declared by {CORPUS_INDEX}",
            )


if __name__ == "__main__":
    unittest.main()
