# File and analysis checks

## Files

Run from the repository root:

```bash
python notebooks/support/replication/verify_files.py --repo .
```

The file manifest contains paths, sizes and SHA-256 values. This command checks the listed files, notebook syntax and directory layout. Model execution, runtime compatibility and generated analysis outputs require their own checks.

## Applicability study

[N08_Aggregation.ipynb](notebooks/N08_Aggregation.ipynb) calculates the analysis from saved observations. The [table source map](notebooks/support/replication/final_table_sources.csv) identifies the inputs and calculation routes. The [analysis notes](notebooks/support/replication/final_analysis_limits.md) specify units, denominators, eligibility rules and comparison families. Unavailable, unsupported and inconclusive outcomes have separate labels.

The [interval notes](notebooks/support/replication/bootstrap_variation.md) describe the bootstrap procedures and differences between calculated and printed interval endpoints. These differences do not establish a unique historical random-number sequence. Pendulum R112 has an unresolved association between a seed label and its historical caller.

| Configuration | Data and analysis scope |
| --- | --- |
| Taxi | Native-truth calculations use saved AdaStop reference classifications. |
| FrozenLake | Matched outcomes have one repetition per framework and condition. Input-overlap intersections are exact only where saved counts identify them. |
| Connect4 | The experiment uses the 64-channel checkpoint and configuration-specific STARLA and native-procedure inputs. |
| CartPole | The 1,647 unresolved QD-Testing dynamics-action-swap cases have no matched new-failure rate or interval. |
| LunarLander | Saved input identifiers do not identify every physical reset payload. The separate six-unit μPRL replay requires the complete event payloads. |
| Crafter | The H250 analysis excludes native learning. Image arrays are not inputs to N08. |
| Pendulum | Native calculations use saved score vectors. Historical journal checks are separate from score-vector analysis. |

[Execution inputs](notebooks/support/replication/execution_inputs.md) describes agent files, test inputs and runtime requirements. [Framework fidelity](notebooks/support/replication/fidelity_index.md) identifies original, adapted and restricted procedures. PDF identities are listed in [final_document_manifest.json](notebooks/support/replication/final_document_manifest.json).

## TCP study

The TCP analysis and data are in [Phase_2_TCP](Phase_2_TCP/README.md). Its aggregation notebook checks run identifiers and complete method families before calculating paired comparisons. The methods and input files are described in that directory.
