"""Verify default preparation survives relocation, without training or env paths."""
import ast
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ProjectPathsTests(unittest.TestCase):
    def test_default_preparation_and_notebooks_after_project_move(self):
        with TemporaryDirectory(prefix="ms-relocation-") as temporary:
            project = Path(temporary) / "before"
            project.mkdir()
            for name in ["src", "configs"]:
                shutil.copytree(ROOT / name, project / name, ignore=shutil.ignore_patterns("__pycache__"))
            (project / "notebooks").mkdir()
            for name in ["notebooks/label_variants_comparison.ipynb", "notebooks/Classic_ML_descision_2.ipynb"]:
                shutil.copy2(ROOT / name, project / name)
            for day in ["2026-10-01", "2026-10-17", "2026-10-23"]:
                directory = project / "data/marketscreener-2026-10-v1/raw/marketscreener" / day
                directory.mkdir(parents=True)
                from datetime import datetime, timezone
                start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)
                with (directory / "FIXTURE.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["timestamp", "symbol", "rd_value", "open", "high", "low", "close", "volume", "signal_barrier"])
                    for i in range(90):
                        writer.writerow([start+i*60000, "FIXTURE", 0, 100+i, 101+i, 99+i, 100+i, 1, "audit-only"])
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "src.data.prepare_dataset"], cwd=project, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            moved = project.with_name("after")
            self.assertEqual(moved.parent, Path(temporary))
            project.rename(moved)
            config = json.loads((moved / "data/processed/configs/cnn65.json").read_text("utf-8"))
            for key in ["data_dir", "artifacts_dir", "split_config"]:
                self.assertFalse(Path(config[key]).is_absolute())
            self.assertTrue((moved / config["split_config"]).is_file())
            self.assertTrue((moved / config["data_dir"] / "train/symbol=FIXTURE.csv.gz").is_file())
            probe = "from src.data.datasetCNN import load_config,combined_paths; c=load_config('data/processed/configs/cnn65.json'); assert len(combined_paths(c,'train'))==1; print('relocated data loaded')"
            result = subprocess.run([sys.executable, "-B", "-c", probe], cwd=moved, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            # Execute only notebook path setup. No model, label or training cells run.
            notebook = json.loads((moved / "notebooks/Classic_ML_descision_2.ipynb").read_text("utf-8"))
            setup = next("".join(c["source"]) for c in notebook["cells"] if "BASE = PROJECT_ROOT" in "".join(c.get("source", [])))
            setup = setup[setup.index("PROJECT_ROOT = next("):setup.index("# Контракт окна")]
            probe = (
                "from pathlib import Path\nimport sys\n" + setup
                + "\nassert PROJECT_ROOT == Path(sys.argv[1]).resolve()"
                + "\nassert BASE == PROJECT_ROOT / 'data/processed/ready'"
                + "\nassert (BASE / 'train/symbol=FIXTURE.csv.gz').is_file()"
                + "\nassert PARQ == PROJECT_ROOT / 'artifacts/gbm'"
            )
            for cwd in (moved, moved / "notebooks"):
                with self.subTest(cwd=cwd):
                    result = subprocess.run(
                        [sys.executable, "-B", "-X", "utf8", "-c", probe, str(moved)],
                        cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
            label_nb = json.loads((moved / "notebooks/label_variants_comparison.ipynb").read_text("utf-8"))
            source = "\n".join("".join(c.get("source", [])) for c in label_nb["cells"] if c.get("cell_type") == "code")
            self.assertNotIn("MS_DATA_ROOT", source)
            self.assertNotIn("MS_LABEL_OUTPUT", source)
            fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "candidate_paths")
            namespace = {"PROJECT_ROOT": moved, "DATA_DIR_NAME": "marketscreener-2026-10-v1"}
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "<notebook-paths>", "exec"), namespace)
            self.assertEqual(namespace["candidate_paths"](), [moved / "data/marketscreener-2026-10-v1"])


if __name__ == "__main__":
    unittest.main()
