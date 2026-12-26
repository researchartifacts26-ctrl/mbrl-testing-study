"""A failed post-restoration acceptance check must block later execution."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from lunar_revision.campaign import preflight
from lunar_revision.config import default_config
from lunar_revision.provenance import ProvenanceError


class PreflightGateTests(unittest.TestCase):
    def test_post_restore_failure_retains_diagnostic_and_returns_no_subject(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = default_config()
            config["project_root"] = temporary
            error = ProvenanceError("fixture: sham changed the clean action")
            error.component_report = {"status": "failed", "development_only": True,
                                      "attempted_physical_executions": 2}
            subject = Mock()
            subject.verify_components.side_effect = error
            with patch("lunar_revision.campaign.resolve_agents_root", return_value=Path(temporary)), \
                 patch("lunar_revision.provenance.inventory_subject", return_value={"fixture": True}), \
                 patch("lunar_revision.campaign._recover", return_value=subject), \
                 patch("lunar_revision.campaign._subject_manifest", return_value={"subject_id": "fixture"}), \
                 patch("lunar_revision.campaign.make_workload_plan", return_value={"budget_table": []}):
                report, recovered = preflight(config)
            self.assertIsNone(recovered)
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(report["component_verification"], error.component_report)
            self.assertTrue(list(Path(temporary).rglob("*Diagnostics.zip")))


if __name__ == "__main__":
    unittest.main()
