from dataclasses import replace
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest

from src.cli import _build_config, _build_parser
from src.core.workflow import run_stark
from src.demo import build_demo_tasks
from src.evaluation import DemoEvaluator
from src.providers import MockProvider


ROOT = Path(__file__).resolve().parents[1]


class RecordingProvider(MockProvider):
    def __init__(self):
        super().__init__()
        self.contexts = []

    def propose_plan(self, task, node, context):
        self.contexts.append(context)
        return super().propose_plan(task, node, context)


class ReleaseProfileTests(unittest.TestCase):
    def test_combined_profile_uses_frozen_public_wiki_and_separate_fresh_journal(self):
        with TemporaryDirectory() as tmp:
            args = _build_parser().parse_args(['run-demo','--task','square_list','--experiment','quick',
                '--provider','mock','--route-config','all_mock','--search-config','memory_wiki_sm86',
                '--max-attempts','2','--output-dir',tmp])
            config = _build_config(args,'quick')
            self.assertTrue(config.long_term_memory_enabled)
            self.assertTrue(config.operator_memory_public_corpus)
            self.assertFalse(config.operator_memory_public_only)
            self.assertFalse(config.profile_feedback_enabled)
            task = replace(build_demo_tasks()[0], backend='cuda')
            first = RecordingProvider()
            self.assertFalse(Path(config.long_term_memory_path).exists())
            run_stark(task,config,first,DemoEvaluator())
            self.assertTrue(Path(config.long_term_memory_path).exists())
            self.assertTrue(first.contexts)
            self.assertEqual(first.contexts[0].long_term,[])
            self.assertTrue(first.contexts[0].operator_memory)
            second = RecordingProvider()
            run_stark(task,config,second,DemoEvaluator())
            self.assertTrue(second.contexts[0].long_term)

    def test_generated_launch_script_does_not_persist_credentials(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'launch.sh'
            script = 'source scripts/common.sh\ncommand=(python -V)\nkw_write_launch_script "$1" "$PWD" command\n'
            env = dict(os.environ,OPENAI_API_KEY='test-private-openai-credential',
                       CLAUDE_API_KEY='test-private-claude-credential')
            subprocess.run(['bash','-c',script,'test',str(output)],cwd=ROOT,env=env,check=True)
            text = output.read_text()
            self.assertNotIn('test-private-',text)
            self.assertNotIn('export OPENAI_API_KEY=',text)
            self.assertNotIn('export CLAUDE_API_KEY=',text)


class MusaReleaseProfileTests(unittest.TestCase):
    def _pyproject(self) -> str:
        return (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    def test_musa_extra_does_not_pull_torch(self):
        text = self._pyproject()
        musa = re.search(r"^musa = \[(.*?)\]$", text, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(musa)
        assert musa is not None
        self.assertNotIn("torch", musa.group(1))
        self.assertIn("numpy", musa.group(1))
        benchmark = re.search(r"^benchmark = \[(.*?)\]$", text, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(benchmark)
        assert benchmark is not None
        self.assertIn("torch>=2.7", benchmark.group(1))

    def test_project_urls_point_at_the_musa_fork_and_keep_upstream(self):
        text = self._pyproject()
        self.assertIn("fqh220318/KernelWeaver_MUSA", text)
        self.assertIn("yijiaduan111/KernelWeaver", text)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("fqh220318/KernelWeaver_MUSA", readme)
        self.assertIn("yijiaduan111/KernelWeaver", readme)
        self.assertIn("docs/MUSA_SETUP.md", readme)
        self.assertNotIn("git clone --branch feature/memory-wiki", readme)

    def test_musa_setup_document_names_the_eval_repo_contract(self):
        doc = ROOT / "docs" / "MUSA_SETUP.md"
        self.assertTrue(doc.is_file())
        text = doc.read_text(encoding="utf-8")
        for token in (
            "src/kernelbench/gpu.py",
            "musa_operator_eval/evaluator/run_task.py",
            "--kernelbench-root",
            "--judge run_task",
            "--require-judge-pass",
            "Evidence boundary",
        ):
            self.assertIn(token, text)

    def test_environment_yml_documents_the_musa_extra(self):
        text = (ROOT / "environment.yml").read_text(encoding="utf-8")
        self.assertIn(".[musa,test]", text)
        self.assertIn(".[benchmark,test]", text)
        self.assertIn("torch_musa", text)

    def test_license_stays_mit(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)


if __name__=='__main__':
    unittest.main()
