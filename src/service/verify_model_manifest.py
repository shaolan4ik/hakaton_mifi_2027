"""Verify documented artifacts and schema links without loading models or using API."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local(path, archived_reports=None):
    resolved = (ROOT / path).resolve()
    if ROOT not in resolved.parents:
        raise ValueError(f"Missing or external resource: {path}")
    if resolved.is_file():
        return resolved
    relative = Path(path)
    if relative.is_relative_to("reports"):
        if archived_reports is None:
            raise ValueError(f"Missing report evidence: {path}. Pass --archived-reports DIRECTORY.")
        archived = (archived_reports / relative.relative_to("reports")).resolve()
        if archived_reports in archived.parents and archived.is_file():
            return archived
    raise ValueError(f"Missing or external resource: {path}")


def verify_resource(item, archived_reports=None):
    path = local(item["path"], archived_reports)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != item["sha256"] or path.stat().st_size != item["bytes"]:
        raise ValueError(f"Documented resource changed: {item['path']}")


def verify(root=ROOT, *, archived_reports=None):
    if Path(root).resolve() != ROOT:
        raise ValueError("Run this validator from the supplied source tree")
    if archived_reports is not None:
        archived_reports = Path(archived_reports).resolve(strict=True)
        if not archived_reports.is_dir():
            raise ValueError("--archived-reports must point to a directory")
    manifest = read(ROOT / "manifests/model-manifest.json")
    schema = read(local(manifest["feature_schema"]))
    local(manifest["model_card"])
    if manifest["manifest_version"] != "marketscreener-model-manifest-v1":
        raise ValueError("Unsupported manifest version")
    if schema["schema_version"] != "marketscreener-feature-schema-v1":
        raise ValueError("Unsupported feature schema version")
    checked = 0
    for item in manifest["resources"] + schema["sources"]:
        verify_resource(item, archived_reports)
        checked += 1
    verify_resource(manifest["evaluation"]["prediction_export"], archived_reports)
    if schema["transport"]["feature_columns"] != ["rd_value","open","high","low","close","volume"]:
        raise ValueError("Transport feature order mismatch")
    if schema["target"]["class_values"] != [-1,0,1] or schema["window"]["steps"] != 64:
        raise ValueError("Window or class mismatch")
    registry = read(ROOT / "configs/marketscreener.json")["models"]
    for model in manifest["models"]:
        for item in model["artifacts"]:
            verify_resource(item)
            checked += 1
        directory = ROOT / model["bundle_directory"]
        cfg = read(directory / "config.json")
        if (cfg["model_version"] != model["model_version"] or cfg["window_size"] != 64 or
                cfg["class_values"] != model["classes"]["values"] or cfg["label_alignment"] != "target_row" or cfg["use_rd"]):
            raise ValueError("Model configuration mismatch")
        description = schema["models"][model["feature_schema_id"]]
        if description["bundle_directory"] != model["bundle_directory"]:
            raise ValueError("Wrong model-schema binding")
        if model["bundle_directory"] not in [entry["directory"] for entry in registry]:
            raise ValueError("Documented bundle not selected by service configuration")
        h = hashlib.sha256()
        for name in model["bundle_file_order"]:
            h.update(name.encode())
            h.update((directory / name).read_bytes())
        if h.hexdigest() != model["bundle_id"]:
            raise ValueError("Bundle namespace does not match documented artifact")
        evaluation = read(local(model["evaluation"]["report"], archived_reports))
        for metric,value in model["evaluation"]["metrics"].items():
            if value != evaluation["metrics"][metric]:
                raise ValueError("Model card manifest metric differs from evaluation")
        if model["id"] == "lightgbm":
            columns = read(directory / "FEATURE_COLS_FINAL.json")
            tree = ast.parse((directory / "features_final.py").read_text(encoding="utf-8"))
            assignments = [n for n in tree.body if isinstance(n,ast.Assign) and
                any(isinstance(t,ast.Name) and t.id=="FEATURE_COLS_FINAL" for t in n.targets)]
            if len(assignments)!=1 or ast.literal_eval(assignments[0].value)!=columns or description["feature_order"]!=columns:
                raise ValueError("LightGBM feature order mismatch")
            text = (directory / "lgb_12_final.txt").read_text(encoding="utf-8")
            if ("max_feature_idx=11\n" not in text or "num_class=3\n" not in text or
                sum(line.startswith("Tree=") for line in text.splitlines()) != model["artifact_description"]["num_trees"]):
                raise ValueError("LightGBM dimensions or tree count mismatch")
        else:
            scaler = read(directory / "normalization.json")
            if (scaler["feature_columns"] != description["feature_order"] or scaler["mode"] != "relative_robust"
                    or len(scaler["symbols"]) != description["normalization"]["train_symbols"]):
                raise ValueError("CNN preprocessing mismatch")
    comparison = read(local(manifest["evaluation"]["report"], archived_reports))
    if comparison["windows"] != manifest["evaluation"]["common_windows"] or comparison["status"] != "complete":
        raise ValueError("Evaluation count/status mismatch")
    reproduction = read(local(manifest["data"]["label_reproduction"]["report"], archived_reports))
    if not reproduction["matchesReference"] or reproduction["outputRows"] != manifest["data"]["label_reproduction"]["rows"]:
        raise ValueError("Label reproduction evidence mismatch")
    print(json.dumps({"status":"OK","models":len(manifest["models"]),"checked_resources":checked+1,
                      "class_order":[-1,0,1],"model_loading_performed":False},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-reports", type=Path, help="Directory containing the archived report evidence")
    verify(archived_reports=parser.parse_args().archived_reports)
