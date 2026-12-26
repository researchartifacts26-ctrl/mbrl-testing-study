# Historical/new-result reconciliation

The supplied `N06_Dreamerv3_Crafter.ipynb` is historical evidence, not a certified trained-controller loader. It sets `USE_REAL_DREAMER=False`; its observation-agnostic stochastic policy cannot establish tested Dreamer behaviour. The disabled real branch did not verify learned tensors and carried recurrent state with incorrect constant episode flags. Its version comment did not pin the cloned source.

| Historical issue | Corrected implementation | Consequence |
|---|---|---|
| Stochastic fallback used by default | Real source checkpoint and author-policy/tensor gate | Do not pool old fallback outcomes with new Dreamer outcomes |
| Global carry/constant flags | Episode-private recurrent state, proper first/terminal flags, executed-action feedback | New controller identity |
| Whole archive extraction and unpinned clone | Selected completed checkpoint, pinned source/runtime, persistent acting-only cache | Engineering savings with recorded provenance |
|540 normal vs360 white-box horizons | Uniform540-step policy suffix | Historical white-box outcomes are not directly equivalent |
| Ad hoc early stalls and framework exemptions | Full suffix execution, diagnostic stagnation, shared prospective primary oracle | Different oracle version; recompute where complete old raw evidence permits |
| Achievement earned in setup could count as agent success | Save handover snapshot; require new policy-suffix progress | Prepared starts remain explicit |
| Crafter object-set ordering affects replay | Named stable-order environment correction and full-state replay check | Different environment profile; do not silently pool |
| Statistical alarms represented as one synthetic episode failure | Native score/dataset/program/population decisions separated | Historical FR/APFD for these rows not comparable |
| Episode failures used as distinct fault catalogue | Direct failure yield/types/coverage; APFD undefined without matrix | No fabricated APFD/APFD-time replacement |
| GMBT artifact detaches novelty loss | Labelled corrected paper-objective gradient/forward-noise variant | Report both corrections as adaptations, not unchanged native artifact |
| Framework names implied native mechanisms even when requirements absent | Per-operator source/precondition ledger | Unsupported and missing-artifact cases visible |
| One-run/ambiguous timing | Exclusive observed segments and ten valid run aggregation | Old unknown timing is not repaired by imputed zeros |

The historical checkpoint is preserved as a source artifact. Demonstrating load compatibility does not recover its missing historical source/training provenance. A source/config correction, genuinely restored checkpoint, new continuation-window condition and revised oracle receive separate identities and interpretation.

This implementation supports responses to the reviewer concerns with auditable evidence. It does not establish that all original claims have already been corrected in the manuscript, supply missing experiments for other six subjects, or guarantee reviewer acceptance.

