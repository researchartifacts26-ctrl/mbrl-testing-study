"""Generate publication artifacts from reconciled frozen Pendulum analyses."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

from harmonized_reports import (canonical, dump, sha, save_dict_rows, save_rows,
                                write_pdf, write_latex, write_html, RQS)
from harmonized_figures import build_figures
from closure_tables import build, HISTORICAL_TABLES


def additional_figures(analysis, native, root):
    """Exact saved-quantile / same-case sensitivity / native-decision visuals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    import numpy as np
    root.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "pets_closure_extra_v2"})
    output = []

    def save(fig, fid, stem, title, caption, rows):
        files = {}
        for ext in ("png", "pdf", "svg"):
            path = root / (stem + "." + ext)
            fig.savefig(path, dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
            raw = path.read_bytes()
            files[ext] = {"path": path.name, "sha256": sha(raw), "bytes": len(raw)}
        plt.close(fig)
        save_dict_rows(root / (stem + "_data.csv"), rows)
        output.append(dict(id=fid, title=title, caption=caption, outputs=files,
                           png_path=str(root / (stem + ".png"))))

    rows = sorted([r for r in analysis["tables"]["return_distribution_groups"]
                   if r["condition"] == "cem_low_elites" and r["cohort"] == "whole_evaluation_comparison_candidate"], key=lambda r: r["framework"])
    if len(rows) != 7:
        raise ValueError("Expected seven CEM distributions")
    fig, ax = plt.subplots(figsize=(7.16, 3.8))
    for i, r in enumerate(rows):
        ax.plot([r["minimum"], r["maximum"]], [i, i], color="#286A7D", lw=1)
        ax.plot([r["q05"], r["q95"]], [i, i], color="#4C9396", lw=4)
        ax.plot([r["q25"], r["q75"]], [i, i], color="#83BDB5", lw=11, solid_capstyle="butt")
        ax.plot(r["median"], i, "o", color="#233C43", markersize=3)
    ax.axvline(-300, color="#A45B44", ls="--", lw=1, label="Primary failure cutoff -300")
    ax.set_yticks(range(7), [r["framework"] for r in rows])
    ax.set_xlim(min(r["minimum"] for r in rows)-50, 0)
    ax.set_xlabel("Total base task return (200 steps)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    save(fig, "P1", "P1_CEM_return_severity", "CEM reverse-elite return severity",
         "Empirical eligible-episode summaries, not confidence intervals: thin line min-max; thick line 5th-95th percentile; pale box interquartile range; point median. All 34,996 returns are below even -1,000, far from the unchanged primary cutoff -300. Severity still varies even when binary failure is saturated.", rows)

    configured = (-400., -350., -300., -250.)
    rows = [r for r in analysis["tables"]["threshold_sensitivity_groups"]
            if r["cohort"] == "whole_evaluation_comparison_candidate" and r["threshold"] in configured
            and r["incomplete_return_denominator_runs"] == 0]
    methods = sorted({r["framework"] for r in rows})
    conditions = ["clean", "sham", "cem_low_elites", "dyn_delta_0p9", "member_lock_0"]
    labels = ["Clean", "Sham", "CEM reverse", "Delta 0.9", "Member 0"]
    fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.6), sharey=True)
    colors = ["#286A7D", "#A45B44", "#637F3F", "#725C89", "#1F6E58", "#AD7A2B", "#537BB3"]
    for ax, condition, label in zip(axs.flat, conditions, labels):
        for method, color in zip(methods, colors):
            rr = sorted([r for r in rows if r["condition"] == condition and r["framework"] == method], key=lambda r: r["threshold"])
            if len(rr) != 4:
                raise ValueError("Threshold sensitivity matrix incomplete")
            ax.plot([r["threshold"] for r in rr], [100*r["mean_run_failure_rate"] for r in rr], "o-", ms=2.5, lw=1, color=color, label=method)
        ax.axvline(-300, color="#A4B4B8", ls="--", lw=.8)
        ax.set_title(label, fontsize=9)
        ax.set_xticks(configured)
        ax.tick_params(labelsize=7)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axs[0, 0].get_legend_handles_labels()
    axs[1, 2].axis("off")
    axs[1, 2].legend(handles, legend_labels, loc="center", frameon=False, fontsize=8)
    fig.supxlabel("Reclassification threshold (primary remains -300)", fontsize=9)
    fig.supylabel("Mean run task-failure rate (%)", fontsize=9)
    fig.tight_layout()
    save(fig, "P2", "P2_same_case_threshold_sensitivity", "Same-saved-case oracle sensitivity",
         "Each cutoff reclassifies the same saved eligible episodes; the adaptive test generators were not rerun at alternative thresholds. These retrospective sensitivity curves do not justify selecting a cutoff to obtain a desired ranking. Full-precision run/group counts and the extended CEM severity checks remain exported.", rows)

    fo = native["tables"]["rlmutation_first_order_tests"]
    mp = native["tables"]["muprl_training_pair_tests"]
    lnames = ["M_p0.5", "M_p1", "Ra_p0.5", "Ra_p1", "R_p0.5", "R_p1", "MSU", "POC_sgd", "ILF_l1", "PAC_tanh"]
    rnames = sorted({r["configuration"] for r in mp})
    left = np.array([[int(next(r["native_killed"] for r in fo if r["configuration"] == name and r["environment_index"] == j)) for j in range(9)] for name in lnames])
    right = []
    for name in rnames:
        line = []
        for block in range(1, 11):
            r = next(r for r in mp if r["configuration"] == name and r["training_block"] == block)
            line.append(2 if r["original_weaker"] else int(r["native_killed"]))
        right.append(line)
    cmap = ListedColormap(["#E7F1EE", "#286A7D", "#B4BCC1"])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5], 3)
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 4.0))
    for ax, array, names, title, xlabel in ((axs[0], left, lnames, "RLMutation: 9 environments", "Boundary-environment index (zero-based)"),
                                             (axs[1], np.array(right), rnames, "μPRL: 10 training blocks", "Training block (one-based)")):
        ax.imshow(array, cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xticks(range(array.shape[1]), list(range(9)) if ax is axs[0] else list(range(1, 11)), fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_xticks(np.arange(-.5, array.shape[1]), minor=True)
        ax.set_yticks(np.arange(-.5, len(names)), minor=True)
        ax.grid(which="minor", color="white", lw=1)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(handles=[Patch(facecolor=cmap(i), label=label) for i, label in enumerate(["Not natively killed (not equivalence)", "Natively killed", "Weaker-original exclusion"])], loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1), w_pad=2)
    save(fig, "P3", "P3_native_kill_decisions", "Native killing is distinct from population selection",
         "Left: 72/90 saved RLMutation kill decisions are true; eight configurations are killed everywhere and two nowhere, leaving no intermediate HOM parents. Right: one of 100 μPRL training pairs is natively killed and two pairs are excluded as weaker-original; no configuration reaches the >=0.5 eligible-pair killability threshold. Axes have different units. Native tests are not independent common-FR contrasts or proof of unique real-world faults. The μPRL generator mutation scores remain undefined because no eligible configuration exists.", fo+mp)
    dump(root / "additional_figure_manifest.json", output)
    return output


def manuscript_notes(derived, native, statistics_result):
    lines = ["# PETS-Pendulum: manuscript-ready evidence and interpretation", "",
             "Version 2, 4 December 2026. Saved-data analysis/reporting contribution; no new experimental executions.", "",
             "## What is ready", "",
             "The fixed snapshot has been reconciled and the supported descriptive, native, counterfactual, cost-scope and statistical analyses completed. Use the main/supplementary PDFs, T1-T5/S1-S23, seven shared figure concepts and three PETS-specific diagnostic panels. The identical reporting slots support integration with Taxi/Connect Four without copying their oracles or statistical designs.", ""]
    for rq, title, question, refs in RQS:
        lines += ["## " + rq + ": " + title, "", derived["closure_findings"][rq], "", "Evidence: " + ", ".join(refs) + ".", ""]
    lines += ["## Native mutation results: wording to retain", "",
              "The completed corrected-C RLMutation population contains ten first-order configurations from seven named operator families, evaluated over ten training blocks and nine boundary environments. Eight configurations were natively killed in every tested environment (M_p0.5, M_p1, Ra_p0.5, Ra_p1, R_p0.5, R_p1, MSU, POC_sgd); ILF_l1 and PAC_tanh were killed in none. Therefore the source's nontrivial first-order parent set was empty and no higher-order combinations were eligible. This is a completed selection outcome, not missing HOM experiments and not absence of mutation killing.", "",
              "The source uses Gaussian-GLM p < .05 and absolute Cohen d >= .5. The sample unit is a training-block mean of 20 episode returns, with 10 training blocks per group; the stored episodes are not independent statistical replicates. Matched training seeds limit the source independence convention; saved paired sign-flip diagnostics are separate. Source d-as-f power and corrected two-group d/2 power are separate columns, never silently substituted. Thirty-seven of the 90 first-order GLM p-values, plus one of the 28 boundary-search values, are stored numerical-underflow zeros, not exact zero probabilities. Not-killed is not proven equivalence. M/Ra overlap at the dynamics-loss consumer prevents equating nominal labels with independent effective causal fault types.", "",
              "For μPRL, one training pair (NEI_online_2, block 2) is natively killed: original failures 8/25 and mutant failures 16/25, Fisher p=0.04647993597471809; the paired McNemar diagnostic is 0.0078125. Its configuration rate is only 1/10. SLS_warmup_8 and SLS_warmup_12 each exclude block 6 as weaker-original. No configuration reaches native population killability >=.5, so the selected set is empty and strong/weak generator scores and sensitivity are undefined, not zero.", "",
              "## Statistical interpretation", "",
              "The source-derived tester design is independent across frameworks/conditions; same integer repetition labels do not make paired experimental blocks. Use post-hoc conditional source-by-runtime overlap tests as specified in HARDWARE_OVERLAP_CONTRACT.md. All 350 runs remain descriptive. There are 105 computed and 237 held contrasts in the unchanged 342-slot Holm family. Exact allocation counts range from 108 to 4,320; even 1/4,320 = 0.00023148 exceeds .05/342 = 0.00014620. Thus this overlap design cannot reject under the full declared correction. This is a resolution limitation, not a retrospective power calculation and not evidence of equal framework effectiveness. Report effects and exact p-values with the scope; all effect CIs are withheld for singleton weighted cells.", "",
              "The A/B-only independent-run sensitivity yields 34 Holm rejections but assumes that unequal runtime mixtures do not affect the relevant outcome distributions. That assumption is unverified. It is not the primary framework-superiority conclusion. The original paired tests are retained only as superseded historical analysis. Native tests are separate algorithm decisions, not additional members silently inserted into or removed from the common-FR family.", "",
              "## Reproduction levels", "",
              "The supplied notebook is a genuine saved-data analysis reproducer: it verifies its pinned input files, recalculates exact independent-run tests/effects, recomputes μPRL Fisher/McNemar decisions from saved pair outcomes, verifies RLMutation arithmetic from saved statistics, recomputes all normalized GMBT/MDPMorph observations, aggregates selected counterfactual outcomes, validates fixed-panel and prefix denominators, and regenerates tables/figures/PDFs. It additionally refits 80 first-order GLM comparisons and their effect/power/paired diagnostics from 21,600 saved population-evaluation episode returns. All 80 match the original results. The remaining 10 origin-environment and 28 boundary-search score-vector refits are explicitly held because the complete imported origin-block vectors are absent; their saved numeric tests and statistic-arithmetic checks are retained. It does not train agents, rerun environments, invent missing vectors, or replay original physical trajectories.", "",
              "The original full archive audits are included as provenance and optional source-audit scripts. Those deeper checks require the separately preserved original compact and metadata ZIPs. The notebook default intentionally reproduces normalized saved-data analysis without requiring those larger archives; it does not claim a newly performed full-archive audit. Exact statistical result rows must agree; report-runtime versions and PDF metadata may differ.", "",
              "## Final claim restrictions and optional enrichment", ""]
    for limit in derived["closure_limitations"]:
        lines += ["### " + limit["id"] + " - " + limit["classification"], "", limit["issue"], "", limit["required_action"], ""]
    lines += ["## Files to use", "",
              "- Main and supplementary PDFs: human-readable evidence and limits.",
              "- tables/: 28 aligned publication slots in CSV and typed JSON.",
              "- full_precision/: original and recovered native, run, counterfactual, threshold, timing and prefix values; no rounding in numerical CSV fields. Files prefixed historical_ are superseded projection evidence, not current claim status or intervals; see full_precision/README.md.",
              "- statistics/: exact hardware-overlap tests, retained/excluded IDs, eligibility plan and separately labelled source-only sensitivity.",
              "- native_recomputation/: checks regenerated from frozen native outcomes/events, not new experiments.",
              "- evidence/: original audit receipts, regenerated normalized summaries and fixed-panel evidence.",
              "- archive/: superseded earlier analysis, retained for traceability, not the current claim-status source.",
              "- docs/: detailed statistical/native/evidence contracts and validation reports.",
              "- MANIFEST.json: output byte hashes. Code and pinned inputs are in the replication package/notebook.", ""]
    return "\n".join(lines)


def build_report(inputs, root, statistics_result, native_recomputed, *, emit=print):
    root = Path(root)
    analysis = inputs["ORIGINAL_ANALYSIS.json"]
    comparison = inputs["ORIGINAL_EXPLORATORY_COMPARISON.json"]
    evidence = inputs["EVIDENCE_CLOSURE.json"]
    native = inputs["NATIVE_CLOSURE.json"]
    guidance = inputs["GUIDANCE_MORPH_CLOSURE.json"]
    prefix = inputs["PREFIX_EVIDENCE.json"]
    product, derived, ev, panel = build(analysis, comparison, prefix, inputs["SOURCE_DEFINITION_SETTINGS.json"],
                                       evidence, native, guidance, statistics_result, inputs["INDEPENDENT_FIXED_PANEL.json"])
    for name in ("tables", "full_precision", "evidence", "archive"):
        (root / name).mkdir()
    for t in product["tables"]:
        save_rows(root / "tables" / (t["id"] + ".csv"), t["columns"], t["rows"])
    dump(root / "tables/publication_tables.json", product["tables"])
    # Preserve source tables with an explicit legacy prefix when they contain
    # superseded claim-status text, not current classifications.
    for name, rows in analysis["tables"].items():
        save_dict_rows(root / "full_precision" / (("historical_" if name in HISTORICAL_TABLES else "") + name + ".csv"), rows)
    (root / "full_precision/README.md").write_text(
        "# Full-precision evidence exports\n\nNumerical CSV fields are unrounded. Original projection tables remain traceable to archive/ORIGINAL_ANALYSIS.json.\n\n"
        "The following historical_ files are retained for audit only and do not describe the current closure status, confidence intervals, or inferential assumptions:\n\n" +
        "\n".join("- historical_" + name + ".csv" for name in sorted(HISTORICAL_TABLES) if name in analysis["tables"]) +
        "\n\nUse statistics/ for the controlling independent-run source/runtime-overlap tests; native_recomputation/ and native_score_refits/ for current native checks; evidence/ and tables/S19.csv for current evidence dispositions."
        " In particular, original paired-tester assumptions, 2,000-bootstrap intervals, omitted-array flags and STARLA projection disputes have been superseded, not silently reused.\n",
        encoding="utf-8",
    )
    for collection in (native["tables"], guidance["tables"]):
        for name, rows in collection.items():
            rows = [dict(r) for r in rows]
            for row in rows:
                if "source_gaussian_glm_statistic" in row:
                    row["p_value_numeric_state"] = "STORED_NUMERICAL_UNDERFLOW_ZERO" if row.get("p_value") == 0 else "FINITE_POSITIVE_STORED_P"
            save_dict_rows(root / "full_precision" / (name + ".csv"), rows)
    for name in ("run_prefix_rows", "prefix_summary_rows", "first_failure_physical_rows", "run_distinctness_rows"):
        save_dict_rows(root / "full_precision" / (name + ".csv"), prefix[name])
    for name, rows in (("counterfactual_cases", evidence["counterfactual_cases"]), ("counterfactual_groups", evidence["counterfactual_groups"]),
                       ("recorded_session_receipts", evidence["session_rows"]), ("recorded_store_costs", evidence["timing_rows"]),
                       ("independent_fixed_panel", panel), ("independent_fixed_panel_cases", inputs["INDEPENDENT_FIXED_PANEL.json"]["case_rows"])):
        save_dict_rows(root / "full_precision" / (name + ".csv"), rows)
    dump(root / "evidence/NORMALIZED_EVIDENCE_RECOMPUTATION.json", ev)
    dump(root / "evidence/UPSTREAM_ARCHIVE_AUDIT_SCOPE.json", evidence["verification"])
    dump(root / "evidence/STARLA_RESOLUTION.json", evidence["starla_resolution"])
    dump(root / "evidence/EFFECTIVE_CONFIGURATION.json", evidence["effective_configuration"])
    dump(root / "evidence/INDEPENDENT_FIXED_PANEL.json", inputs["INDEPENDENT_FIXED_PANEL.json"])
    dump(root / "evidence/MDPMORPH_OPTIONAL_EXACT_TARGET.json", guidance["optional_mdpmorph_raw_targets"])
    dump(root / "archive/ORIGINAL_ANALYSIS.json", analysis)
    dump(root / "archive/SUPERSEDED_PAIRED_COMPARISON.json", comparison)
    # The original projection includes obsolete top-level audit/protocol flags.
    # Keep those only in the exact archived source, not interleaved with the
    # current closure object. All numerical tables have explicit exports.
    dump(root / "CLOSURE_ANALYSIS.json", {
        "version": derived["closure_version"],
        "summary": derived["summary"],
        "closure_findings": derived["closure_findings"],
        "closure_limitations": derived["closure_limitations"],
        "original_summary_before_closure": derived["original_summary_before_closure"],
        "current_publication_tables": "tables/publication_tables.json",
        "current_statistical_inference": "statistics/HARDWARE_OVERLAP_STATISTICS.json",
        "current_native_recomputation": "native_recomputation/",
        "current_native_score_refits": "native_score_refits/NATIVE_REFIT_VALIDATION.json",
        "current_evidence": "evidence/",
        "original_projection": "archive/ORIGINAL_ANALYSIS.json",
        "historical_table_exports": derived["table_version_scope"]["historical_only_tables"],
        "scope": "Current saved-data closure; original projection audit/protocol flags remain historical in archive/ only",
    })
    dump(root / "PUBLICATION_TABLE_ALIGNMENT.json", product["alignment"])
    dump(root / "RESEARCH_QUESTIONS.json", [{"id": r, "title": t, "question": q, "evidence": e} for r,t,q,e in RQS])
    dump(root / "SOURCE_PROVENANCE.json", inputs["SOURCE_PROVENANCE.json"])
    dump(root / "REFERENCE_REPORTING_CONTRACT.json", inputs["REFERENCE_REPORTING_CONTRACT.json"])
    emit("Rendering seven shared figures and three PETS-specific diagnostic panels")
    figure_manifest = build_figures(product, root / "figures")
    figures = figure_manifest["figures"] if isinstance(figure_manifest, dict) else figure_manifest
    for f in figures:
        f["png_path"] = str(root / "figures" / f["outputs"]["png"]["path"])
    extra = additional_figures(analysis, native, root / "additional_pets")
    emit("Writing main and supplementary PDFs, HTML and LaTeX")
    write_pdf(root / "PETS_Pendulum_Design_and_Reporting_v2.pdf", product["tables"], figures+extra, derived, prefix_evidence=prefix)
    write_pdf(root / "PETS_Pendulum_Supplementary_v2.pdf", product["tables"], figures+extra, derived, prefix_evidence=prefix, supplementary=True)
    write_latex(root, product["tables"], False)
    write_latex(root, product["tables"], True)
    write_html(root, product["tables"], figures+extra, derived, prefix)
    (root / "PETS_Pendulum_Manuscript_Ready_Notes.md").write_text(manuscript_notes(derived, native, statistics_result), encoding="utf-8")
    (root / "Figures.tex").write_text("% Requires graphicx. All captions/scopes are supplied in the figure manifests.\n" + "\n".join(
        "\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{" + ("figures/" if f["id"] in {"F1","F2","F3","SF1","SF2","SF3","SF4"} else "additional_pets/") + f["outputs"]["pdf"]["path"] + "}\n\\caption{"+f["id"]+". "+f["title"]+". Full denominators and interpretation limits are in the figure manifest.}\n\\end{figure}" for f in figures+extra), encoding="utf-8")
    status = dict(version="pets_saved_data_publication_closure_v2", saved_data_analysis_complete=True,
                  reporting_alignment_complete=True, main_tables=5, supplementary_tables=23, shared_figures=7,
                  pets_specific_figures=3, common_runs=350, snapshot_stores=995, snapshot_records=576277,
                  native_details_recovered=True, all_scientific_claims_or_experiments_complete=False,
                  publication_scope="Supported saved-data configuration contribution with explicit exclusions; author review and cross-configuration integration remain",
                  experimental_execution_enabled=False, new_experiments_started=False, collection_started=False,
                  original_locks_released=0, original_evidence_modified=False, primary_oracle_changed=False,
                  full_source_archive_audit_reperformed_this_run=False, raw_physical_trace_replay_performed=False,
                  normalized_evidence_checks_passed=True, statistics_recomputed=True,
                  native_pair_tests_recomputed=100, glm_saved_statistic_arithmetic_checks=90,
                  glm_score_vector_refits_performed=80, origin_and_boundary_vector_refits_held=38,
                  optional_mdpmorph_heldout_details_recovered=False, documented_limits=derived["closure_limitations"],
                  python=platform.python_version(), rendering_packages={p: importlib.metadata.version(p) for p in ("numpy","matplotlib","reportlab","Pillow")})
    dump(root / "PUBLICATION_STATUS.json", status)
    (root / "README.txt").write_text("PETS-Pendulum publication closure, version 2\n\nOpen PETS_Pendulum_Design_and_Reporting_v2.pdf, then the supplementary PDF.\nRead PETS_Pendulum_Manuscript_Ready_Notes.md for supported claims and exclusions.\nAll 28 shared table slots and 7 shared figure roles match the Taxi/Connect Four report structure.\nThree additional Pendulum figures show return severity, threshold sensitivity and native kill decisions.\nThe accompanying replication notebook recomputes analyses from pinned normalized saved evidence.\nNo experiment, original-data repair, collector restart or lock release is performed.\nThe archive/ folder and full_precision/historical_* files preserve superseded status/statistical text, not current conclusions. See full_precision/README.md.\nStatistics are post-hoc, source/runtime-overlap conditional; zero Holm rejections are resolution-limited, not equivalence.\nNo eligible native mutation population means undefined generator scores, not zero.\nOne optional MDPMorph held-out-detail note can be recovered with the exact-file reader; no held-out FPR is claimed without it.\n", encoding="utf-8")
    return status
