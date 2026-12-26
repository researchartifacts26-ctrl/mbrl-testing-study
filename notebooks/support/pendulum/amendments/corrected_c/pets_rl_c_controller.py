"""Production evaluation policy for the separately identified RLMutation worker.

Ordinary finite CEM populations use the frozen evaluator unchanged. A population
with a nonfinite score is recomputed using the GPU-verified conditional reward
correction. This module never changes the learner or a global core function.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import torch

import PETS_RLMutation_Numerical_Check as verified
from pets_revision.subject import PETSSubject
from pets_revision.util import EvidenceError, digest, plain

PROTOCOL = 'pets_rlmutation_guarded_native_evaluation_v1'
NUMERICAL_HELPER_SHA256 = 'e099003115dd5e64a99f17799313532a6b72db76d53ad97141270736c5255fdf'
CORE_SOURCE_ID = '31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83'
_LOADED_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def policy_identity():
    """Stable execution policy, excluding runtime, session and training identity."""
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _LOADED_SHA256:
        raise EvidenceError('The loaded evaluation-policy module changed on disk.')
    if hashlib.sha256(Path(verified.__file__).read_bytes()).hexdigest() != NUMERICAL_HELPER_SHA256:
        raise EvidenceError('The verified numerical helper changed.')
    return {
        'protocol': PROTOCOL,
        'controller_helper_sha256': _LOADED_SHA256,
        'numerical_helper_sha256': NUMERICAL_HELPER_SHA256,
        'frozen_core_source_id': CORE_SOURCE_ID,
        'scope': 'completed_native_asset_evaluation_only; frozen_learning_unchanged',
        'finite_population': 'frozen_evaluator_returned_unchanged',
        'nonfinite_population': 'same_candidates_and_member_recomputed_with_verified_conditional_reward_correction',
        'finite_candidate_scores': 'bitwise_equality_required_after_recomputation',
        'neural_dtype': 'float32', 'accumulation': 'original_float32_order',
        'state_projection': 'none', 'action_fallback': 'none',
        'unresolved_numerical_values': 'preserve_frozen_error',
    }


class FastGuardedSubject(PETSSubject):
    """Evaluation wrapper with a finite fast path and durable telemetry support."""
    def __init__(self, original, execution_identity):
        if original.backend != 'batched_semantic' or original.condition != {'kind': 'clean'}:
            raise EvidenceError('The RLMutation evaluator requires a clean batched native subject.')
        if original.dtype != torch.float32:
            raise EvidenceError('The RLMutation evaluator requires the frozen float32 neural model.')
        self.evaluation_policy = policy_identity()
        self.policy_id = digest(self.evaluation_policy)
        self.execution_identity = plain(copy.deepcopy(execution_identity))
        super().__init__(original.model, original.cfg, checkpoint_hash=original.checkpoint_hash,
                         device=original.device, normalization=copy.deepcopy(original.normalization),
                         backend=original.backend, condition=copy.deepcopy(original.condition),
                         origin=original.origin, manifest=copy.deepcopy(original.manifest))
        self.original_controller_id = original.controller_id
        self.original_subject_id = original.subject_id
        self.controller_id = digest({'original_controller_id': original.controller_id,
                                     'evaluation_policy_id': self.policy_id,
                                     'execution_identity': self.execution_identity})
        self.subject_id = digest({'model': self.model_id, 'controller': self.controller_id})
        if hasattr(original, 'training_instance_id'):
            self.training_instance_id = original.training_instance_id
        self.begin_episode()

    def begin_episode(self):
        self.plan_calls = 0
        self.current_iteration = 0
        self._iteration_counter = 0
        self.guard_events = []
        self._population_events = []
        self.last_failed_attempt = None
        self._episode_totals = {'plan_calls': 0, 'finite_population_calls': 0,
                                'recomputed_population_calls': 0, 'recovered_reward_entries': 0,
                                'unresolved_reward_entries': 0, 'additional_model_forward_calls': 0,
                                'additional_candidate_transition_evaluations': 0}

    def episode_telemetry(self):
        return plain({'evaluation_policy_id': self.policy_id,
                      'original_controller_id': self.original_controller_id,
                      'corrected_controller_id': self.controller_id,
                      'model_id': self.model_id, **self._episode_totals,
                      'last_failed_attempt': copy.deepcopy(self.last_failed_attempt)})

    def _evaluate(self, obs, actions, idx, *, reward_policy=None, reference=False, audit=False):
        if reference or reward_policy is not None or self.condition != {'kind': 'clean'}:
            raise EvidenceError('Unsupported reward/controller intervention in RLMutation corrected evaluation.')
        iteration = self._iteration_counter
        self._iteration_counter += 1
        original_returns, original_read = PETSSubject._evaluate(
            self, obs, actions, idx, reward_policy=reward_policy, reference=False, audit=audit)
        finite = np.isfinite(original_returns)
        if finite.all():
            self._episode_totals['finite_population_calls'] += 1
            return original_returns, original_read

        self._episode_totals['recomputed_population_calls'] += 1
        self._episode_totals['additional_model_forward_calls'] += int(actions.shape[1])
        self._episode_totals['additional_candidate_transition_evaluations'] += int(actions.shape[0] * actions.shape[1])
        before = len(self.guard_events)
        self.current_iteration = iteration
        corrected, corrected_read = verified.GuardedDiagnosticSubject._evaluate(
            self, obs, actions, idx, reward_policy=None, reference=False, audit=audit)
        events = self.guard_events[before:]
        self._episode_totals['recovered_reward_entries'] += sum(e['recovered_entries'] for e in events)
        self._episode_totals['unresolved_reward_entries'] += sum(e['unresolved_entries'] for e in events)
        finite_unchanged = original_returns[finite].tobytes() == corrected[finite].tobytes()
        reads_unchanged = (len(original_read) == len(corrected_read)
                           and all(np.asarray(a).tobytes() == np.asarray(b).tobytes()
                                   for a, b in zip(original_read, corrected_read)))
        event = {
            'cem_iteration': iteration, 'member': int(idx),
            'candidate_count': int(actions.shape[0]), 'horizon': int(actions.shape[1]),
            'candidate_sha256': hashlib.sha256(np.ascontiguousarray(actions).view(np.uint8)).hexdigest(),
            'original_nonfinite_candidate_count': int((~finite).sum()),
            'corrected_nonfinite_candidate_count': int((~np.isfinite(corrected)).sum()),
            'originally_finite_candidate_scores_bitwise_unchanged': finite_unchanged,
            'first_model_read_bitwise_unchanged': reads_unchanged,
            'reward_corrections': copy.deepcopy(events),
        }
        self._population_events.append(event)
        if not finite_unchanged or not reads_unchanged:
            raise EvidenceError('Conditional numerical recomputation changed an originally finite score or model read.')
        # The caller's frozen nonfinite-score guard remains authoritative when
        # weighted rewards, model states or accumulated returns are unresolved.
        return corrected, original_read

    def plan(self, obs, rng, *, options=None, diagnostics=False):
        self.plan_calls += 1
        self._episode_totals['plan_calls'] += 1
        self._iteration_counter = 0
        self.current_iteration = 0
        self.guard_events = []
        self._population_events = []
        try:
            action, details = PETSSubject.plan(self, obs, rng, options=options, diagnostics=diagnostics)
        except Exception as exc:
            self.last_failed_attempt = plain({
                'physical_action_attempt': self.plan_calls,
                'observed_state': np.asarray(obs).tolist(),
                'exception': {'type': type(exc).__name__, 'message': str(exc)},
                'population_recomputations': copy.deepcopy(self._population_events),
                'reward_corrections': copy.deepcopy(self.guard_events),
            })
            raise
        details['numerical_evaluation'] = plain({
            'evaluation_policy_id': self.policy_id,
            'physical_action_attempt': self.plan_calls,
            'population_recomputations': copy.deepcopy(self._population_events),
            'recomputed_population_count': len(self._population_events),
        })
        return action, details


def rollout_with_numerical_telemetry(subject, start, **kwargs):
    """One frozen physical rollout, with correction evidence added before commit.

The C context supplies this through a copied execute-function globals mapping.
No global task or MethodContext function is replaced.
"""
    from pets_revision.task import rollout
    if not isinstance(subject, FastGuardedSubject):
        raise EvidenceError('Worker C native evaluation requires the declared corrected controller.')
    subject.begin_episode()
    result = rollout(subject, start, **kwargs)
    result['numerical_evaluation'] = subject.episode_telemetry()
    return result
