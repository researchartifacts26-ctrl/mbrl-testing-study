# DreamerV3 and Crafter backend: executable claims and evidence

## Historical evidence and recovered source

The supplied N06 notebook's label `DreamerV3 v2.0.0` is a comment, not a pinned
training build. Its installation clones `main`; the default controller is an
observation-agnostic stochastic fallback. The disabled real branch carries memory
across episodes, always sets `is_first=False`, and does not feed back a modified
executed action. Its results cannot establish that a real checkpoint was tested
without separate historical execution evidence.

A previous loader record identified author commit
`cdf570902b1eaba193cc8ef69426cd4edde1b0bc` (11 April 2025). This release supplies a
source hash lock for that exact implementation and its JAX 0.4.33 runtime.
Checkpoint compatibility is verified against actual tensors and computation; the
hash lock does not itself prove that the historical training used this commit.
Primary source: <https://github.com/danijar/dreamerv3/tree/cdf570902b1eaba193cc8ef69426cd4edde1b0bc>.
The author `embodied` API version is 2.0.0, which explains the notebook's ambiguous
version label. Author requirements pin JAX and name minimum Ninjax/Elements
versions; `config/backend_lock.json` pins the tested compatible versions exactly.
The hash lock covers the relevant learner, optimizer, distribution, replay,
selector, stream, environment-wrapper and configuration sources, as well as the
acting model. CUDA plugin/PJRT versions are checked separately from CPU JAX. A
missing unused dependency can be installed without restarting a compatible
already-imported NumPy. A changed imported dependency requests one restart after
installation; the setup receipt records the reason, and mixed loaded stacks
cannot proceed to the experiment.

## Checkpoint restoration and inference reuse

`DreamerSubject.load(staged_manifest, config)` requires a staged configuration,
committed native `agent.pkl`/shards with a `done` marker, and file hashes. It accepts
the source `{params, counters}` format and rejects missing acting components or
nonfinite tensors. It never initializes missing acting tensors. Ninjax executes
with `create=False, modify=False`.

The first import reads the native pickle without creating a second whole-file
byte buffer, selects the actual `enc/`, `dyn/`, `dec/`, and `pol/` tensors, verifies
their identity, and writes an immutable inference cache. A monolithic native
pickle necessarily materializes all its serialized leaves once; peak host RAM
must be measured. Replay files are neither loaded nor required for inference.
Optimizer tensors are discarded after this first import. No full learner is
constructed or compiled during ordinary acting tests.

Subsequent runtime recovery supports `inference_only=True` with
`inference_cache_manifest`, `inference_weights_path`, `config_path`, and
`artifact_id`. The importer verifies the staged inference file on recovery and
the loaded device tensor identities. It does not require the giant native pickle
to be copied or deserialized again. The cache directory belongs to the executing
account's revision tree. Cheap repeated hits are checked by immutable identity
and file metadata within the runtime.

Version 1.0.2 restores cached `bfloat16` parameter leaves from their existing
tensor descriptors. Standard NumPy NPZ preserves their two bytes but can return
the extension dtype as `|V2`. The cache reader applies a bit-preserving bfloat16
view only when the recorded descriptor requires it; keys, shapes and dtypes are
checked, and the original device tensor hashes must still match. No tensor is
numerically converted or reinitialized, and the cache write format and source
tensor identity remain unchanged. Ordinary float32 parameter caches follow the
same prior path.

`switch_checkpoint()` uses the same resident model and compiled functions only
when source, actor/encoder/RSSM configuration, precision, and tensor key/shape
schema match. Historical base manifest/configuration/identity remain immutable.
A variant with incompatible architecture needs a separate worker/model profile;
it is never partially restored into the current model.

## Actual acting computation and recurrent context

The source acting path is encoder → recurrent RSSM transition/posterior → actor.
The backend preserves the original preprocessing, architecture, categorical
sampling, precision, and RNG split order. It returns actor probabilities and a
fixed 32-block mean projection of the actual deterministic-plus-stochastic latent
vector. The projection is a declared coverage representation, not a Q-value
vector and not a world-model error oracle. The source has no native per-action
Q-vector for STARLA's Q* abstraction.

Every episode initializes all recurrent carry components. The current observation
receives correct first/last/terminal flags, and the next transition receives the
action actually executed by the environment, including forced setup actions and
explicit control-dropout variants. Terminal observations/flags are recorded
without sampling an unexecuted terminal action. The next episode always resets.

`verify_restore()` uses authentic Crafter observations, independently compares
the instrumented clean policy with the unchanged source policy under identical
carry and PRNG, checks image-dependent actor probabilities, verifies repeated
carry reset, and reports the trained update counter and loaded tensor identity.

For source bfloat16 computation, 1.0.2 compares detached host copies in a standard
NumPy comparison dtype, preserving the source model's compute dtype and the
original `rtol=1e-5`, `atol=1e-6`. This repairs NumPy's unsupported promotion of
the extension dtype in `allclose`. Both the initial-observation and recurrent
executed-action checks require the same pytree structure, leaf shapes and
original dtypes; integer and boolean leaves use exact equality. Nonfinite leaves
fail verification. These are verification-only operations: actual inference,
recurrent state, parameters, sampling and checkpoint contents retain their
original representation. The regression evidence includes the pinned author's
model with actual bfloat16 recurrent leaves, in addition to the earlier float32
development tests. These fixtures cannot establish the user's checkpoint or
production results.

`verify_restore()` also compares a noninitial recurrent step after replacing the previous action
with the actual executed action. The current probe obtains 16 authentic images
from four worlds and charges its 12 physical transitions as preflight work.
Production cannot pass with a marked development fixture. A failed observation
dependence check remains unresolved rather than being replaced by a fallback.

The gradient consumer uses an explicitly scoped float relaxation of the source
encoder's uint8 input assertion. Its convolution, normalization and scaling are
unchanged; perturbations are then quantized to uint8 and executed. It never uses a
surrogate actor or finite-difference noise labelled as a native gradient.
An untargeted iterative perturbation fixes the active actor's original modal
action for the whole PGD sequence. Gradient probes leave recurrent carry and
episode RNG position unchanged and use the active component condition.

Version 1.0.3 retains the author transfer guard and makes the wrapper's host/device
boundaries explicit. The executed-action verification and policy-reference read
fetch their small arrays before host indexing. Dynamic gradient target/episode
flag inputs use explicit device placement, with the same scalar values, dtypes
and weak-type semantics as the prior implicit JIT inputs. The actual compiled
model/gradient definitions, source precision, parameters, sampling and RNG remain
unchanged. These changes neither disable the transfer guard nor add a silent
fallback. The guard-on bfloat16 source fixture covers load, preflight, reference
action, default/explicit gradients, PGD, episode execution and cache reopening;
negative controls verify continued rejection of implicit transfers. The earlier
float32/bfloat16 fixture reports remain historical evidence with the guard off.

## Component fault panel

| Recipe | Actual site | Recorded evidence | Scope |
|---|---|---|---|
| clean | unchanged source acting computation | component reads and actual trace | unmodified subject |
| sham | unchanged source acting computation | identical call shape; zero change | implementation/control check |
| rssm_memory_scale | deterministic recurrent carry before `dyn.observe` | before/after norms and actual delta | MBRL representation/transition condition |
| rssm_posterior_permute | actual posterior categorical state after `dyn.observe`, carried into actor and next transition | posterior delta, consumed state hashes | MBRL inference-state condition |
| encoder_token_scale | encoder tokens before RSSM inference | token delta | generic representation control, optional |

Activation alone is not behavioural failure. Clean/fault validation must establish
policy divergence and external consequences on independently held-out starts.
Reward, continuation and value heads are not called by this acting path and are
not advertised as acting-time behavioural positives. No shortened imagination
or smaller model is introduced as a runtime optimization.

## Crafter version, seeds and recovery

Crafter 1.2.2 and 1.8.3 are materially different environment identities. Version
1.2.2 is the original notebook's pinned evaluation package and is the default.
Its constructor has no `reward` argument, and reset uses
`hash((constructor_seed, episode_number)) % 2**32`. Version 1.8.3 supports `reward`
and uses modulus `2**31-1`. The backend inspects the actual supported constructor
and records version/source hashes. It never silently upgrades the package or
ignores seed-setting errors.

Primary release source: <https://pypi.org/project/crafter/1.2.2/>;
current author source: <https://github.com/danijar/crafter>.

The declared `stable_chunk_order_v1` correction sorts each chunk's entities by
their stable world insertion index before the original source spawn/despawn
routine uses them. The historical routine iterates identity-hashed sets, which
can make identical seed/action sequences diverge after reconstruction. This
correction is named in the environment identity and reconciliation ledger;
`historical_native` remains a separate named profile.

A full state fingerprint includes the world maps, every entity's mutable state,
world RNG, environment counters, unlocked achievements, and action-history hash.
Recurrent carry identity is stored separately. A screenshot is never treated as a
state snapshot. Common tests recover at committed episode boundaries; uncommitted
work may repeat and is accounted for. Native learner snapshots additionally save
the complete environment object graph and verify compatible source identity.

Stable ordering and equal seeds establish a reproducible common action prefix.
After clean/fault policies diverge, branch-dependent random consumption may also
diverge; the campaign does not claim exact exogenous coupling on those branches.

### Tester setup and the policy handover

Action prefixes and learned setup controllers execute in the real environment.
Every setup transition is charged and recorded. A successful handover receives
the complete declared policy horizon; prefix work is additional setup cost. A
controller checks its target after its final allowed setup transition, then
either hands over or returns an inconclusive setup. Failed setup never consumes
a full policy suffix that cannot become an eligible test.

The prospective task oracle counts newly unlocked achievements after handover.
It stores the inventory and achievement counters at the handover, then measures
policy return, policy length, and the step of the last newly unlocked achievement
relative to that boundary. Previously earned tester achievements are not credited
to the tested actor. Raw whole-trajectory return, all achievement counters,
observations, actions, rewards and phases remain available for independent
re-evaluation. Setup-only traces and shorter native goal/death monitoring runs
remain outside the common full-horizon oracle denominator.

## Genuine native learning and its boundaries

`run_learning_job()` invokes the original full `Agent.train`, replay and sequence
stream. It preserves the source batch size, sequence length, training ratio,
imagination horizon, precision and learning modules. Only a consumer with an
explicit prospective physical-step/update budget can call it. Existing matching
native receipts are reused by scientific identity, not by framework name.

Continuation windows require the full native optimizer/learner checkpoint and a
compatible replay manifest. Parsed manifest identities must match the frozen
learning job, and every loaded native input has a declared size and checksum.
All source-format replay files discovered by the author loader must be covered;
an unlisted shard cannot enter training. Repeated jobs in the same runtime reuse
verified checksums only while path, size, timestamps and expected hash are
unchanged. Same-job recovery uses its own complete snapshot without rereading
the original giant weights or replay. Each continuation window uses a new
declared collector/training seed and
are named continuation-window conditions. They are not historical process RNG
continuations, and they are not full-training mutations active from the original
initialization. From-start native jobs require their own independent seeds and
budgets. A weights-only input does not satisfy continuation prerequisites.

The source collector is made synchronous and seeded under
`source_full_learner_synchronous_seeded_collection_v1`. Source model updates,
replay sampling mechanics and batching remain in the author code. Any difference
in execution schedule from the historical asynchronous collector is disclosed.
Replay warmup is preserved; a too-small exposure with zero genuine updates is
inconclusive, never a trained mutant.

Selected source mutation operators RN/M/Ra/R/MTS/MSU act during actual transition
ingestion, and their physical truth is retained separately. The M/Ra sampling
window is a declared 2,048-transition history. SDF changes the source horizon
parameter corresponding to gamma; NEI uses the already-reduced prospective
budget exactly once; SEC, SNU and SPV act on the original entropy/slow-value
configuration fields. Operator invocation and changed-value counts are separate.

The backend also contains explicitly scoped optional PAC/ILF/NR/NDF/POC source
transformations. These are outside the selected production operator profile
unless prospectively configured and separately verified. POC requires from-start
initialization because it changes optimizer-state structure. None is described
as scientifically inapplicable merely because it is outside the selected profile.

Native snapshots preserve full model/optimizer/normalizer tensors, source
counters, policy synchronization state, pending asynchronous outputs, recurrent
training/policy carry, replay sampler RNG/order, active replay chunk links,
sequence-stream state including the current batch, collector environment states,
mutation RNG/history, reward-policy traces, episode records, and timing. Only
changed replay chunks are newly written. Atomic commit pointers retain the prior
valid checkpoint. A failed runtime repeats work since the last durable commit;
interrupted unobserved time remains a timing gap.
Each completed learning episode is an actual environment episode. Its trace file
has a size/checksum recorded at first write and retained in recovery state. The
learning trace manifest names the training instance and reward policy, and the
completion receipt contains the manifest checksum. Partial final episodes are
counted separately rather than invented as complete learning epochs.

## Verification status

Local backend tests use actual author code, actual Crafter, and explicitly marked
small development tensors. They validate executable restoration, policy/carry
semantics, component hooks, gradients, native full learner updates, and recovery.
They do not establish that the user's external trained checkpoint was restored or
that any production repetition ran. The notebook's real checkpoint preflight and
first-repetition review are required before reporting study outcomes.

`validation/run_backend_source_checks.py` provides a reproducible, optional CPU
check using the real pinned source and a clearly marked small untrained fixture.
Its fixture update counter is zero. `--native-resume` additionally executes real
full learner updates and compares all model and optimizer tensors after a forced
postcommit interruption with an uninterrupted matched control. The saved
`validation/backend_native_resume.json` records a successful development check:
four genuine optimizer updates, ten physical steps and identical final native
tensors/counters. These checks are not rerun automatically in the user's Colab
campaign and do not consume the user's saved agent or training budget.
