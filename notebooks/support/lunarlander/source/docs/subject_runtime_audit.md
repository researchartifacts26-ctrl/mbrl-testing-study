# MuZero LunarLander: subject recovery and execution audit

## What is established

The supplied historical notebook imports `games.lunarlander.Game` and the MuZero-General
network, runs actual MCTS, selects its action at temperature zero, and disables root
exploration noise. The episode harness uses a maximum of 1,000 decisions and classifies
the final **wrapped** episode return below 50 as a failure. Its checkpoint selection
routine ranks filename digits, and its policy-factory seed is not applied. The revision
removes both problems: checkpoint selection is explicit or uniquely resolved, and each
episode has isolated, recorded environment, search and intervention RNG streams.

The published artifact was recovered from
`researchartifacts26-ctrl/mbrl-testing-study` at commit
`4fb488465fa5fc62d674fc7b9437a29011d58aa9`, path
`agents/muzero/lunalander/model.checkpoint.zip`. Its 100,079 bytes have SHA-256
`e35caa344e5128ff087e7c4c65e6a202a4f9a3f5f57ddc24aa3f9f55a027e3db`, exactly matching the
supplied handoff inventory. The earlier inventory commit `b4c355...` could not be fetched;
the present recovery is established by the artifact's byte hash, not by substituting a
different named checkpoint. The `.zip` suffix contains a **native PyTorch serialization
archive**, with 78 members; it is not an outer ZIP that should be unpacked looking for a
`.checkpoint` file.

The checkpoint has network weights and optimizer state, and records training step
799,999. It does not contain a complete saved MuZero configuration or replay buffer.
Inference can load successfully without replay. Those weights and optimizer state do
not, by themselves, establish exact continuation of the original training process.
The candidate source default has `training_steps=200000`; this is another reason not to
call current/default training settings the recovered historical learner.

## A material environment ambiguity

The source revision that matches the old notebook's APIs is vendored verbatim from
MuZero-General commit `0825bd544fc172a2e2dcc96d43711123222c4a2f`. It is explicitly labelled
a **reconstruction candidate**, not an established historical source version. The
upstream repository changed substantially on 26 October 2026; cloning its current
default branch would change network/environment/search code.

At candidate revision `0825bd`, `Game` constructs its own `DeterministicLunarLander`.
The `gym.make("LunarLander-v2")` alternative is commented out. Terrain and engine
dispersion differ from ordinary stochastic LunarLander, and `Game.step` divides the
environment reward by three. Consequently, wrapped return 50 corresponds to raw return
150 under this candidate; it is not raw return 50. The implementation preserves the
actual imported `Game` wrapper and its reward scale. It does not upgrade to Gymnasium
or relabel the candidate as vanilla LunarLander-v2.

Historical execution requires a provenance sidecar that identifies the checkpoint,
source, effective inference architecture and search configuration, original
environment/binding versions and actual historical evidence files. A separately
declared reconstruction is executable, but retains a different identity and an explicit
rationale. The normal preflight exposes absent evidence before production scheduling.
Tensor-shape compatibility is a load check, not proof of training/source provenance.

## Engineering decisions that preserve semantics

`provenance.py` stages only the selected subject artifact and imports it once. A cache
receipt records source stat information and hashes. Restarts revalidate staged bytes;
episodes do not rehash or reload the model. Checkpoint format detection distinguishes
native Torch ZIPs from outer archives and rejects ambiguous candidates. The shared
source tree is read-only.

`subject.py` uses the upstream network and selects the original `MCTS`, `Node`,
`MinMaxStats` and `SelfPlay.select_action` AST definitions from the pinned source file.
Their algorithm is not rewritten. This avoids importing Ray actors, Nevergrad and
training workers for inference. A private NumPy facade supplies the same RandomState
choice/Dirichlet operations used by the original implementation. There is one resident
model per worker, a new tree per decision, and a private environment per episode.
No MCTS simulation count or ordinary episode horizon is reduced as an optimization.

Numerical checks accumulate device-side flags and synchronize once per decision.
Observed backup updates are audited around the original `backpropagate` call; they do
not replace it. Source hashes, dependency version lookups and reward-wrapper parsing
are cached. CPU/GPU profiling uses identical real observations, weights, search seeds
and simulation counts; it reports action/visit agreement and does not silently change
the device or introduce unverified batching.

`environment.py` constructs real episode starts. Optional initial-force x/y inputs
intercept the two verified reset uniform draws within their original [-1000,1000]
support, while consuming the original RNG draws. All other reset mechanics run
unchanged. Changed gravity or side-engine power are separately identified environment
adaptations. Tester action prefixes and DLBT reachability setup execute actual actions
and retain actor labels. Sensor scripts affect observations presented to the agent;
they never pretend to restore physics from an eight-number observation.

The runtime saves observed and physical observations, actions proposed/executed,
actor tags, raw/base/transformed rewards, termination flags, Box2D body/leg/contact
evidence, actual initial forces, RNG state, MCTS visits/Q estimates/root values, fault
reads, model-query counts, and timings. Physics snapshots are audit evidence and are
explicitly marked non-restorable. Recovery repeats only an uncommitted episode from
its original seed/input recipe. Ordinary task episodes retain the 1,000-step horizon;
explicit native property windows have `oracle_eligible=false` and are not entered as
shortened common-task episodes.

## Oracles and component interventions

The record preserves both the historical wrapped-return-50 diagnostic and a physical
crash/out-of-bounds outcome. Landing success requires a rested body on the pad with
both legs in contact and no crash/out-of-bounds flag. Resting off the pad is separate.
Timeout/truncation is a label, not an automatic physical failure. Runtime/numerical
errors have null failure truth and are ineligible for task failure-rate denominators.
The selected primary oracle is part of the frozen profile and is shown separately from
the legacy diagnostic; old/new failure rates are not assumed interchangeable.

The small component panel contains clean and sham controls, recurrent hidden-state
attenuation, recurrent action aliasing, reward-support sign reversal, value-support
sign reversal and zero search discount. Recipes act on active inference boundaries
without copying or changing the stored base weights. Model queries, changed internal
values, altered hidden-state consumption and actual search backups are recorded.
Internal activation alone does not establish a behavioural fault or a framework true
positive. Independent matched validation supplies that separate claim.

## Executed validation and limits

The 14 tests in `tests/test_subject_runtime.py` verify checkpoint serialization,
ambiguous-checkpoint rejection, historical provenance blocking, legal reset inputs,
terminal/timeout/process-error distinctions, clean/sham/restart equivalence,
component exposure, prefix actors, exploratory behaviour, native cloned controllers,
reward transforms and equivalence to the original uninstrumented MCTS decisions.
These tests use explicit development fixtures and do not certify historical provenance.

An additional bounded development probe used the exact recovered published checkpoint:
one complete ordinary episode (maximum 1,000 steps), seven three-step component
windows and eight CPU timing decisions. The complete episode landed after 468 steps,
with wrapped return 85.6291 (raw 256.8874) and 23,868 model queries. On this development
CPU it took 13.7655 seconds, comprising 13.3634 seconds of inference/planning and
0.3821 seconds of environment interaction. Source/model cold load after import/staging
took 0.1032 seconds. This is one measured development execution, not an estimated
Colab repetition or a campaign runtime guarantee.

The same three-step probes produced clean/sham actions `[2,2,3]`; hidden-state scale
`[3,3,3]`; action alias `[3,2,2]`; reward sign `[3,0,0]`; value sign `[1,3,2]`; zero search
discount `[2,2,2]`. This establishes that the actual recovered weights exercise the
implemented component paths and that these probes can alter actions. It does not
establish independent truth for future tester cases or production detection rates.

The local runtime was Python 3.12.14, Gym 0.23.1, Box2D 2.3.10, NumPy 2.3.5 and
Torch 2.5.1+cpu. Those are recorded development/reconstruction versions. GPU behaviour,
the running Colab account, current Drive contents and the exact historical Gym/Box2D
versions have not been verified here. **Production tester repetitions executed: zero.**

The complete development report and compressed full trace are included under
`validation/public_checkpoint_development_report.json` and
`validation/public_checkpoint_full_episode_development.json.gz`.

## Primary source locations

- [Original pinned MuZero-General source](https://github.com/werner-duvaud/muzero-general/tree/0825bd544fc172a2e2dcc96d43711123222c4a2f).
- [Pinned LunarLander Game/config/environment](https://github.com/werner-duvaud/muzero-general/blob/0825bd544fc172a2e2dcc96d43711123222c4a2f/games/lunarlander.py).
- [Pinned actual MCTS and action selection](https://github.com/werner-duvaud/muzero-general/blob/0825bd544fc172a2e2dcc96d43711123222c4a2f/self_play.py).
- [Pinned network/support transforms](https://github.com/werner-duvaud/muzero-general/blob/0825bd544fc172a2e2dcc96d43711123222c4a2f/models.py).
- [Recovered public checkpoint](https://github.com/researchartifacts26-ctrl/mbrl-testing-study/blob/4fb488465fa5fc62d674fc7b9437a29011d58aa9/agents/muzero/lunalander/model.checkpoint.zip).

The upstream license and byte hashes accompany the vendored files. The supplied
historical notebook is the authority for what was actually coded in the old study;
the candidate source establishes compatibility, not an otherwise missing execution
record.
