"""Recalculate the saved FrozenLake muPRL final-stage population outcomes."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return [{key: json.loads(value) for key, value in row.items() if value != ""}
                for row in csv.DictReader(stream)]


@contextmanager
def original_module(source, contract):
    source = Path(source).resolve()
    with TemporaryDirectory(prefix="frozenlake_native_analysis_") as temporary:
        if source.is_file():
            if sha256(source) != contract["scientific_source_archive_sha256"]:
                raise ValueError("The scientific source archive differs from the recorded source")
            with zipfile.ZipFile(source) as archive:
                for name in archive.namelist():
                    relative = Path(*Path(name).parts[1:])
                    if str(relative) in contract["scientific_source_file_sha256"] or str(relative) == "tasks/dynaq_frozenlake/native_learning_settings.json":
                        target = Path(temporary) / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(name))
            source = Path(temporary)
        for relative, expected in contract["scientific_source_file_sha256"].items():
            if sha256(source / relative) != expected:
                raise ValueError(f"Scientific source changed: {relative}")
        names = [name for name in sys.modules if name == "frozenlake_revision" or name.startswith("frozenlake_revision.")]
        previous = {name: sys.modules.pop(name) for name in names}
        old_path = list(sys.path)
        try:
            sys.path.insert(0, str(source / "src"))
            module = importlib.import_module("frozenlake_revision.mutation_native")
            settings = json.loads((source / "tasks/dynaq_frozenlake/native_learning_settings.json").read_text())["μPRL"]
            yield module, settings
        finally:
            sys.path[:] = old_path
            for name in list(sys.modules):
                if name == "frozenlake_revision" or name.startswith("frozenlake_revision."):
                    sys.modules.pop(name)
            sys.modules.update(previous)


def recalculate(data_dir, source, output_dir):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output_dir == data_dir or output_dir in data_dir.parents or output_dir.is_relative_to(data_dir):
        raise ValueError("Output must be separate from the saved native inputs")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty output directory")
    contract = json.loads(Path(__file__).with_name("analysis_contract.json").read_text())
    names = ("blocks.csv", "selections.csv", "population_outcomes.csv", "settings.json", "provenance.json")
    before = {name: sha256(data_dir / name) for name in names}
    blocks = read_csv(data_dir / "blocks.csv")
    selection_rows = read_csv(data_dir / "selections.csv")
    selections = {row["condition"]: row["selection"] for row in selection_rows}
    if len(selections) != len(selection_rows):
        raise ValueError("Duplicate native calibration selection")
    targets = read_csv(data_dir / "population_outcomes.csv")
    settings = json.loads((data_dir / "settings.json").read_text())
    provenance = json.loads((data_dir / "provenance.json").read_text())
    if set(selections) != {row["condition"] for row in targets} or set(selections) != {row["condition"] for row in blocks}:
        raise ValueError("Selection, block and population condition identities differ")
    if len({row["condition"] for row in targets}) != len(targets) or len({row["unit_id"] for row in blocks}) != len(blocks):
        raise ValueError("Duplicate native population or block identity")
    calculated = []
    with original_module(source, contract) as (module, source_settings):
        expected_hash = contract["scientific_source_file_sha256"]["src/frozenlake_revision/mutation_native.py"]
        if provenance["scientific_source_sha256"] != expected_hash or settings != source_settings:
            raise ValueError("Native source/settings differ from the recorded CSV export")
        for target in targets:
            condition = target["condition"]
            group = sorted((row for row in blocks if row["condition"] == condition), key=lambda row: row["run"])
            selection = selections[condition]
            selected = {value["id"] for value in selection["selected"].values()}
            if [row["run"] for row in group] != list(range(1, settings["population_size"] + 1)):
                raise ValueError("A native population lacks its exact recorded training blocks")
            if selection.get("heldout_test_outcomes_used") is not False or selection.get("selection_uses") != "calibration outcomes only":
                raise ValueError("Calibration selection provenance is incomplete")
            if any(set(row["results"]) != selected or row["selection_hash"] != module._digest(selection) for row in group):
                raise ValueError("Final blocks differ from the saved calibration selection")
            actual = {"condition": condition, **module.aggregate_muprl(group, settings)}
            if actual != target:
                raise ValueError(f"Native population outcome differs: {condition}")
            calculated.append(actual)
    if any(sha256(data_dir / name) != value for name, value in before.items()):
        raise RuntimeError("Saved inputs changed during recalculation")
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in calculated for key in row))
    with (output_dir / "population_outcomes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in calculated:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                             for key, value in row.items()})
    audit = {"status": "match", "scope": "Saved muPRL final stage only", "native_population_outcomes": len(calculated),
             "final_blocks": len(blocks), "selection_bindings_verified": True, "source_identity_verified": True,
             "saved_inputs_unchanged": True, "whole_campaign_results": "pending", "input_sha256": before,
             "training_or_policy_executions": False, "missing_values_replaced_with_zeros": False}
    (output_dir / "validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    return {"validation": audit, "outcomes": calculated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "source", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    result = recalculate(**vars(parser.parse_args()))
    print(json.dumps(result["validation"], indent=2))


if __name__ == "__main__":
    main()
