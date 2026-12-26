"""Release-level guards against using preview assumptions as observed science."""
from dataclasses import asdict
from types import SimpleNamespace

from pets_revision.config import StudyConfig
from pets_revision.planning import build_workload_plan, freeze_adaptations
from pets_revision.subject import PETSConfig


def test_dry_workload_preview_does_not_freeze_assumed_subject(tmp_path):
    config=StudyConfig(project_root=str(tmp_path),frameworks=("Indago",),
                       method_settings={"Indago":{"provenance_mode":"genuine_training_transfer"}})
    before=asdict(config)
    plan=build_workload_plan(config)
    assert asdict(config)==before
    assert plan["subject_restored"] is False
    actual=SimpleNamespace(cfg=PETSConfig(ensemble_size=2,hidden_dim=16),model_id="verified_distinct_architecture")
    freeze_adaptations(config,actual)
    assert config.method_settings["Indago"]["training_request"]["architecture"]["hidden_dim"]==16
    assert config.method_settings["Indago"]["training_request"]["architecture"]["ensemble_size"]==2
