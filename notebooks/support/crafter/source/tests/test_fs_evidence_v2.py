"""Ten synthetic FS evidence scenarios; missing witnesses never pass."""
import unittest
import numpy as np
from crafter_revision import fs_evidence as fs

settings = dict(observation_low=0., observation_high=255.,
                include_Dreamer_numerical_extension=True, check_achievement_monotonicity=True)


def trace():
    result = dict(observations=np.zeros((3, 2, 2, 3), np.uint8),
                  actions=np.asarray([1, 2], np.int32), proposed_actions=np.asarray([1, 2], np.int32),
                  action_probabilities=np.full((2, 17), 1/17),
                  latent_projection=np.zeros((2, 32)), achievements=np.zeros((3, 22), np.int32))
    result.update(fs.initial_trace_fields(fs.capture_initial_episode_status(9, 0, 10000)))
    return result


class FSEvidenceV2Tests(unittest.TestCase):
    def test_ten_reviewed_evidence_scenarios(self):
        x = trace(); r = fs.evaluate_trace(x, settings)
        assert r["native_alarm"] is False and r["status"] == "completed"
        assert r["Dreamer_extension"]["actor_probabilities_finite"] is True
        assert all(r["Dreamer_extension"][name] is None for name in
                   ("latent_features_finite", "rssm_deter_finite", "rssm_stoch_finite"))
        assert r["narrower_diagnostics"]["latent_projection_finite"]["value"] is True

        x = trace(); del x["initial_terminal_evidence_source"]
        assert fs.evaluate_trace(x, settings)["properties"]["initial_not_terminal"] is None

        for health, step in [(0, 0), (9, 10000)]:
            x = trace(); x.update(fs.initial_trace_fields(fs.capture_initial_episode_status(health, step, 10000)))
            r = fs.evaluate_trace(x, settings)
            assert r["properties"]["initial_not_terminal"] is False and r["native_alarm"] is True

        x = trace(); x["initial_is_final"] = np.asarray(True)
        assert fs.evaluate_trace(x, settings)["properties"]["initial_not_terminal"] is None

        x = trace(); x["action_probabilities"][0, 0] = np.nan
        r = fs.evaluate_trace(x, settings)
        assert r["Dreamer_extension"]["actor_probabilities_finite"] is False and r["native_alarm"] is False

        x = trace(); x["proposed_actions"][0] = 17
        assert fs.evaluate_trace(x, settings)["properties"]["action_domain"] is False
        assert fs.evaluate_trace(x, settings)["native_alarm"] is True

        x = trace(); x["rssm_deter"] = np.zeros((0, 10))
        assert fs.evaluate_trace(x, settings)["Dreamer_extension"]["rssm_deter_finite"] is None

        x = trace(); x["latent_features"] = np.zeros((2, 100)); x["latent_features"][0, 0] = np.inf
        r = fs.evaluate_trace(x, settings)
        assert r["Dreamer_extension"]["latent_features_finite"] is False
        assert r["narrower_diagnostics"]["latent_projection_finite"]["value"] is True

        x = trace(); x["achievements"][0, 0] = 1
        r = fs.evaluate_trace(x, settings)
        assert r["narrower_diagnostics"]["achievement_count_monotonicity"]["value"] is False
        assert r["native_alarm"] is False

if __name__ == "__main__":
    unittest.main()
