# Indago: genuine chronological history prerequisite

The selected Indago variant fits a class-weighted failure predictor from the
subject's genuine training configurations/outcomes, then uses failure-seeded
hill climbing with classifier-saliency mutation. Re-running the frozen final
agent on newly chosen states does not reconstruct that training history.

The historical model weights alone are insufficient. The pipeline therefore
reports `blocked_missing_artifact` when no matched history is available; this
is not scientific inapplicability and not a completed negative finding.

## Accepted JSON or gzip-compressed JSON

Provide an object with `metadata` and `episodes` (or `history`):

```json
{
  "metadata": {
    "final_subject_checkpoint_sha256": "809d2ecc76e1227c3047343105e642c7d4babf9d058e561cffcd9b7b701560cd",
    "compatible_deployment_controllers": ["historical_head"],
    "provenance_description": "Document the real training run and how this log was produced."
  },
  "episodes": [
    {
      "start": [0.01, -0.02, 0.015, -0.01],
      "failure": false,
      "training_episode": 0,
      "training_instance_id": "actual_original_training_run_identifier",
      "source_checkpoint": "actual_initialization_or_training_lineage_identifier"
    }
  ]
}
```

This single example is a schema illustration, **not training data to run**.
Every row must come from a genuine chronological training episode. Starts must
be legitimate four-coordinate configurations within the declared reset domain.
`failure` is a Boolean with the documented physical-failure meaning; convert
different historical labels only from sufficient original evidence and document
the conversion. Episode order and training-instance identity must be real.

The artifact-level final checkpoint hash must match the tested checkpoint.
An episode's `source_checkpoint` identifies its actual lineage; it is not a
claim that every training episode used the final trained weights. The declared
deployment-controller list requires evidence. Do not list `declared_mcts25`
merely to suppress its compatibility gate when logs cover only historical head
control. Such data may support only the historical condition.

A plain list of rows is also accepted with a separate JSON metadata file supplied
as `history_metadata_path` in the same framework settings.

## Configuration

Before starting production, configure:

```python
FRAMEWORK_SETTINGS = {
    "Indago": {
        "training_history_path": "/content/drive/MyDrive/your_genuine_history.json.gz"
    }
}
```

The adapter verifies the metadata, hashes the source artifact, filters the
declared early 30% of each genuine learning history, and keeps exact input
configurations disjoint across training/validation/test splits. It requires at
least 12 distinct retained configurations and both labels in the fitting split.
Those are minimal implementation support gates, not a guarantee of a useful
predictor or adequate statistical power. Validation/test diagnostics are saved.

The fitted numerical parameters, split identities, optimizer data, chronology,
source identities and fit cost are cached under `assets/indago/`. Independent
tester trials reuse this fixed matched asset; their later outcomes are not used
to refit it. Missing or one-class support is not filled with generated labels.

Do not alter the scientific framework settings under an existing production
identity just to add a newly discovered history. Preserve the existing evidence
and declare the compatible follow-on configuration explicitly. Native bounded
continuation traces produced by this package identify a new continuation
subject/program; they do not satisfy a claim about the historical final agent's
training history without a separately justified experiment.
