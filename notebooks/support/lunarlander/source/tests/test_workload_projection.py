"""Resource bounds use native populations and measured evidence explicitly."""
import unittest

from lunar_revision.campaign import (assigned_worker_index, make_workload_plan,
                                    profile_workload_projection)
from lunar_revision.config import default_config
from lunar_revision.subject import FAULT_RECIPES


class WorkloadProjectionTests(unittest.TestCase):
    def test_full_matrix_counts_do_not_invent_checkpoint_identity(self):
        cfg = default_config()
        plan = make_workload_plan(cfg)
        bounds = plan["physical_workload_bounds"]
        self.assertEqual(len(plan["planned_units"]), 830)
        self.assertEqual(plan["nominal_500_product_not_native_budget"], 415000)
        self.assertEqual(bounds["primary_physical_cap_sum"], 476270)
        self.assertEqual(bounds["counterfactual_physical_cap_sum"], 250000)
        self.assertEqual(bounds["procedure_execution_bound_before_recovery"], 441530)
        self.assertEqual(bounds["counterfactual_case_bound_before_recovery"], 246750)
        self.assertEqual(bounds["maximum_new_selfplay_episodes"], 2300)
        self.assertEqual(bounds["maximum_new_optimizer_updates"], 23000)
        self.assertEqual(bounds["base_unique_new_learning_jobs"], 40)
        self.assertEqual(bounds["derived_exact_prefix_assets_without_new_learning"], 10)
        self.assertFalse(bounds["native_asset_identities_resolved"])
        self.assertEqual(plan["native_plan_status"]["status"], "not_resolved")
        rows = {r["framework"]:r for r in bounds["rows"]}
        self.assertEqual(rows["RLMutation"]["primary_cap_per_unit"], 7040)
        self.assertEqual(rows["DLBT"]["shared_preparation_physical_executions_bound"], 360)
        self.assertEqual(rows["NR-RL"]["procedure_fresh_executions_per_unit_bound"], 435)
        self.assertEqual(rows["FS"]["counterfactual_physical_cap_sum"], 0)

    def test_resolved_recipe_counts_match_unresolved_arithmetic(self):
        cfg = default_config()
        actual = make_workload_plan(cfg, {"subject_id":"development_fixture_only",
                                         "checkpoint_sha256":"a"*64, "source_commit":"fixture"})
        unresolved = make_workload_plan(cfg)
        self.assertTrue(actual["physical_workload_bounds"]["native_asset_identities_resolved"])
        for name in ("base_unique_new_learning_jobs", "derived_exact_prefix_assets_without_new_learning",
                     "maximum_new_selfplay_episodes", "maximum_new_optimizer_updates"):
            self.assertEqual(actual["physical_workload_bounds"][name], unresolved["physical_workload_bounds"][name])

    def test_explicit_shared_asset_owner_and_independent_unit_partition(self):
        cfg = default_config()
        cfg.update(worker_count=3, preparation_owner_index=1)
        cfg["native"]["learning_owner_index"] = 2
        for name in ("DLBT", "GMBT", "Indago"):
            self.assertEqual(assigned_worker_index(cfg, name, "0"), 1)
        for name in ("RLMutation", "F-Oracle", "AlphaTest", "μPRL"):
            self.assertEqual(assigned_worker_index(cfg, name, "0"), 2)
        self.assertEqual(assigned_worker_index(cfg, "QD-Testing", "b"), 2)
        cfg["preparation_owner_index"] = 3
        with self.assertRaises(ValueError): assigned_worker_index(cfg, "DLBT", "0")

    def test_measured_time_and_storage_ranges_preserve_scope(self):
        cfg = default_config()
        bounds = make_workload_plan(cfg)["physical_workload_bounds"]
        # Synthetic development measurements test the arithmetic only.
        report = profile_workload_projection(cfg, [
            {"steps":100, "seconds":2, "bytes":10000},
            {"steps":200, "seconds":6, "bytes":30000}], bounds)
        scale = bounds["primary_plus_counterfactual_physical_cap_sum"]
        scenario = report["combined_physical_cap_scenario"]
        self.assertEqual(scenario["physical_executions"], scale)
        self.assertEqual(scenario["serial_execution_seconds_at_horizon"], [scale*20., scale*30.])
        for observed, expected in zip(scenario["compressed_trace_GB_linear_horizon_scenario"], [scale*.0001, scale*.00015]):
            self.assertAlmostEqual(observed, expected)
        self.assertEqual(report["sampled_episode_steps"], [100,200])
        self.assertTrue(any("not confidence intervals" in s for s in report["interpretation"]))
        self.assertTrue(any("partial subtotal" in s for s in report["interpretation"]))
        empty = profile_workload_projection(cfg, [], bounds)
        self.assertEqual(empty["status"], "unmeasured")

    def test_fault_taxonomy_marks_value_as_shared_with_model_free_rl(self):
        self.assertFalse(FAULT_RECIPES["value_sign"]["mbrl_specific"])
        self.assertIn("shared_with_model_free", FAULT_RECIPES["value_sign"]["fault_specificity"])
        for name in ("dynamics_latent_scale", "dynamics_action_alias", "reward_sign", "planner_discount_zero"):
            self.assertTrue(FAULT_RECIPES[name]["mbrl_specific"])
        for name in ("clean", "sham"):
            self.assertFalse(FAULT_RECIPES[name]["mbrl_specific"])


if __name__ == "__main__": unittest.main()
