"""PETS publication views using the recovered Taxi / Connect Four reporting slots.

This renderer consumes frozen, verified saved-data summaries. It never imports
experimental code, changes an oracle, or creates a new significance test.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import zipfile

VERSION = "pets_publication_closure_v2"
RQS = [
    ("RQ1", "Failure exposure", "How effective are existing RL testing frameworks at exposing observable failures in MBRL agents?", ["F1", "S3", "S5", "S6", "S7"]),
    ("RQ2", "Failure-discovery efficiency", "How efficiently do the frameworks expose failures in terms of executed test cases and, where comparable, elapsed time?", ["S13", "S16", "SF2"]),
    ("RQ3", "Variation across configurations", "How do framework effectiveness and efficiency vary across the selected MBRL agent-task configurations?", ["T1", "T2", "T3", "S21", "S23"]),
    ("RQ4", "Computational cost", "What are the computational costs of applying existing RL testing frameworks to MBRL agents?", ["S14", "S15", "SF3", "S21"]),
    ("RQ5", "Stability", "How stable are the testing results across repeated trials?", ["S2", "S3", "S11", "S12", "S13"]),
    ("RQ6", "Failure diversity", "Which types of observable failures do the frameworks expose, and how does failure diversity vary across frameworks?", ["S17", "SF1", "SF4"]),
    ("RQ7", "MBRL-specific faults", "To what extent do the frameworks expose the observable consequences of selected injected MBRL-specific faults?", ["T4", "F2", "F3", "S4", "S5", "S6", "S7"]),
]


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def text(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite value in publication view")
        return f"{value:.4g}" if value and abs(value) < .01 else f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ").replace("\u2212", "-")


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return canonical(value).decode()
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def save_rows(path, columns, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            if len(row) != len(columns):
                raise ValueError("Table width mismatch: " + str(path))
            writer.writerow([csv_value(x) for x in row])


def save_dict_rows(path, rows):
    columns = sorted({k for row in rows for k in row})
    save_rows(path, columns, [[row.get(k) for k in columns] for row in rows])


def findings(analysis, prefix_evidence=None):
    if "closure_findings" in analysis:
        return analysis["closure_findings"]
    tables = analysis["tables"]
    bycondition = {r["condition"]: r for r in tables["condition_pooled_return_distributions"]}
    cem = bycondition["cem_low_elites"]
    n = cem.get("finite_returns", cem.get("episodes"))
    result = {
        "RQ1": (
            "Seven frameworks have complete eligible whole-evaluation results for all five conditions and ten tester repetitions. "
            "All 18 remain in the scope and coverage tables. Other procedures retain their native, restricted, mixed-controller or unresolved endpoints. "
            "Failure rate measures the fraction of generated eligible tests with a task failure; it is not detector accuracy. "
            f"The CEM reverse-elite condition has 100% failure across all 70 eligible runs ({n:,} episodes). This endpoint cannot rank the seven frameworks in that condition."
        ),
        "RQ2": (
            "Observed first-failure ordinals can describe the saved eligible episode sequence. They are not a reconstructed charged physical-test index. "
            "Applicable complete runs without a failure are separated from missing or inapplicable endpoints. Exact elapsed TTF is unavailable where original timing tails and boundaries are incomplete. "
            "APFD and cost-weighted APFD are not computed without an independent fault catalogue and ordered test-by-fault detection matrix."
        ),
        "RQ3": (
            "This is the PETS-Pendulum configuration contribution. Taxi and Connect Four supply the verified report structure, table slots and figure concepts, not PETS measurements or statistical assumptions. "
            "The shared layout supports later cross-configuration synthesis, but no combined seven-configuration ranking or causal algorithm comparison is produced here."
        ),
        "RQ4": (
            "Recorded episode execution costs, observed active-time lower bounds and missing-tail counts are retained with their scopes. "
            "Cumulative clocks are not summed, and overlapping episode/component clocks are not added together. "
            "The compact evidence does not establish complete end-to-end method cost or comparable cross-GPU runtime. Missing cost is not zero."
        ),
        "RQ5": (
            "Equal-weight run means, sample standard deviations and ranges summarize the ten tester repetitions conditional on the saved controller; these are not independently trained agents. "
            "Existing 2,000-resample run-level percentile intervals remain exploratory. Degenerate empirical intervals are flagged rather than presented as zero population uncertainty. "
            "Earlier paired sign-flip results are archived unchanged: paired labels alone do not establish exchangeability. "
            "With ten pairs and the preserved 342-slot Holm family, rejection at 0.05 is not attainable at the test's minimum p-value resolution. Non-rejection is not equivalence."
        ),
        "RQ6": (
            "The symptom tables retain Pendulum's recorded multilabel taxonomy. Low return is the primary task failure under the configured oracle. "
            "Normal 200-step horizon truncation is reported as an observation and is not a failure type on its own. "
            "Counts of observed symptoms, distinct cases and underlying defects are different quantities; none is inferred from a high failure rate."
        ),
        "RQ7": (
            "Fault activation and changed internal components are reported separately from behavioral consequences. "
            "The condition named cem_low_elites reverses the elite ordering and selects low predicted-return elites; it does not merely reduce the elite fraction. "
            "Selected linked clean/fault cases provide descriptive outcome cross-tabulations. Full planner-draw and RNG-trace matching is not established by this projection, so these are not certified causal fault-sensitivity estimates."
        ),
    }
    if prefix_evidence is not None:
        result["RQ2"] = (
            "Additional verification of the 350 eligible candidate stores established the saved zero-based evaluation-scope execution index. "
            "First failure is therefore reported as scope_index + 1; all 350 runs have an observed first event. "
            "Prefixes 50, 100, 250 and 300 are attained by all 350 runs. Only 312 runs attain 500; 38 MDPFuzz runs stop at 499 and are not imputed as 500. "
            "The 50/100/250 prefix grid is retrospective descriptive reporting; 300/500 are present in the frozen source analysis. "
            "These are recorded committed evaluation counts, not exact elapsed time or full-campaign work. APFD requires an independent fault catalogue and test-by-fault detection matrix that this evidence does not supply."
        )
    return result


def _note(table):
    value = table.get("notes", "")
    return " ".join(map(str, value)) if isinstance(value, list) else str(value or "")


def paper_value(value):
    """Compact display only. Typed full precision/identifiers stay in CSV/JSON."""
    if value is None:
        return "—"
    if isinstance(value, dict):
        if set(value) == {"candidate_runs", "decision"}:
            n=value["candidate_runs"]
            return (str(n)+" common runs; native claims separate") if n else "Native / scoped endpoint separately reported"
        return "; ".join(str(k).replace("_", " ")+": "+paper_value(v) for k,v in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(paper_value(x) for x in value)
    if not isinstance(value, str):
        return text(value)
    aliases={
        "clean":"Clean", "sham":"Sham", "cem_low_elites":"CEM reverse",
        "dyn_delta_0p9":"Delta 0.9", "member_lock_0":"Member 0", "original_AB":"Original A/B",
        "NOT_APPLICABLE_TO_NATIVE_TARGET":"NA-target",
        "UNDEFINED_NO_ELIGIBLE_BINARY_NEGATIVE_PAIRS":"UD-ref",
        "STORED_REFERENCE_DISAGREEMENT_ONLY":"OP-rate",
        "DESCRIPTIVE_COMMON":"Descriptive",
        "DESCRIPTIVE_COMMON; INTERVAL_UNAVAILABLE_DEGENERATE":"Descriptive; degenerate CI",
        "NO_COMMON_COHORT; NATIVE/SCOPED_SEPARATE":"Outside common cohort",
        "NO_SELECTED_VALIDATION_CASES":"No selected cases",
        "SELECTED_CASE_DESCRIPTIVE; FULL_RNG_UNVERIFIED":"Selected; RNG unverified",
        "OBSERVED_SAVED_RELATION_CLAIM":"Recorded claim",
        "GENERAL_ACCURACY_NOT_ESTABLISHED":"Accuracy unvalidated",
        "CONTEXT_NOT_FAILURE":"Context, not failure", "OBSERVABLE_OUTCOME":"Observable outcome",
    }
    if value in aliases:
        return aliases[value]
    value = text(value)
    value = re.sub(r"\b[0-9a-f]{64}\b",lambda m:m.group(0)[:12]+"…"+m.group(0)[-8:],value)
    if "_" in value and not ("/" in value or ".py" in value or ".csv" in value):
        value=value.replace("_", " ")
    return value


def paper_view(table):
    """Lossless presentation pivots; full original schema remains beside PDFs."""
    result=dict(table)
    if table["id"]=="S22":
        result["columns"]=["Analytical source table", "Rows", "Field count", "Canonical JSON bytes"]
        result["rows"]=[[row[0],row[1],len(row[2]),row[3]] for row in table["rows"]]
        result["notes"]=_note(table)+" Full field names are preserved in tables/S22.csv and publication_tables.json; this print view shows their count."
    elif table["id"]=="S14" and table.get("column_keys", [])[4:5] == ["scope"]:
        grouped={}
        for row in table["rows"]:
            key=tuple(row[:4]); g=grouped.setdefault(key,{})
            if row[4] in g:raise ValueError("Duplicate recorded cost component in presentation pivot")
            g[row[4]]=(row[5],row[6])
        scopes=("agent_inference_planning","environment_interaction","execution_other")
        if any(set(g)-set(scopes) for g in grouped.values()):
            return result
        rows=[]
        for key,g in grouped.items():
            counts={v[1] for v in g.values()}
            if len(counts)!=1:raise ValueError("Cost component store-count mismatch")
            rows.append([*key,*[g.get(k,(None,None))[0] for k in scopes],next(iter(counts))])
        result["columns"]=["Source","Store kind","Stage","Framework","Inference / planning (s)","Env. (s)","Other (s)","Stores"]
        result["rows"]=rows
        result["notes"]=_note(table)+" Print pivot: the three component columns retain exactly the original source/kind/stage/framework grouping; no new total is calculated."
    elif table["id"]=="S6":
        result["columns"]=["Framework","Condition","Native claim","Unit","Variant","Neg. pairs","False alarms","Rate","Abstain","Unk. truth","Status"]
        result["notes"]=_note(table)+" Display codes: OP-rate = stored operational-reference disagreement only; UD-ref = no eligible negative binary pairs; NA-target = inapplicable native target."
    elif table["id"]=="S16":
        result["columns"]=["Framework","Condition","Prefix N","Runs","Reached","Not reached","FR runs","Mean FR (fraction)","Distinct failing starts"]
    return result


def write_latex(root, tables, supplementary):
    selected = [paper_view(t) for t in tables if t["id"].startswith("S") == supplementary]
    def esc(value):
        value = paper_value(value)
        mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        return "".join(mapping.get(c, c) for c in value).replace("μ", r"\ensuremath{\mu}").replace("π", r"\ensuremath{\pi}").replace("≤", r"\ensuremath{\leq}").replace("×", r"\ensuremath{\times}")
    lines = ["% PETS-Pendulum publication contribution. Full precision is in CSV/JSON.",
             "% Include with longtable,array,booktabs in the parent document. UTF-8 source.",
             r"\begingroup", r"\small", r"\setlength{\tabcolsep}{3pt}"]
    for t in selected:
        width = .92 / len(t["columns"])
        layout = "".join(r">{\raggedright\arraybackslash}p{" + f"{width:.4f}" + r"\linewidth}" for _ in t["columns"])
        lines += [r"\subsection*{" + esc(t["id"] + ". " + t["title"]) + "}", r"\begin{longtable}{" + layout + "}", r"\toprule",
                  " & ".join(esc(c) for c in t["columns"]) + r" \\", r"\midrule\endhead"]
        for row in t["rows"]:
            lines.append(" & ".join(esc(x) for x in row) + r" \\")
        lines += [r"\bottomrule\end{longtable}", r"\noindent " + esc(_note(t)) + r"\par\medskip"]
    lines += [r"\endgroup"]
    name = "Supplementary_Tables.tex" if supplementary else "Main_Tables.tex"
    (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pdf(path, tables, figures, analysis, *, supplementary=False, prefix_evidence=None):
    from matplotlib import font_manager
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
    for name, weight in (("PETS", "normal"), ("PETSBold", "bold")):
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))))
    pdfmetrics.registerFontFamily("PETS", normal="PETS", bold="PETSBold", italic="PETS", boldItalic="PETSBold")
    teal, dark, pale = map(colors.HexColor, ("#286A7D", "#233C43", "#F2F7F6"))
    width = A4[0] - 74
    styles = {
        "title": ParagraphStyle("title", fontName="PETS", fontSize=23, leading=28, textColor=teal, spaceAfter=14),
        "h1": ParagraphStyle("h1", fontName="PETSBold", fontSize=13, leading=17, textColor=teal, spaceBefore=12, spaceAfter=9, keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName="PETSBold", fontSize=10.4, leading=14, textColor=teal, spaceBefore=12, spaceAfter=7, keepWithNext=True),
        "body": ParagraphStyle("body", fontName="PETS", fontSize=9.4, leading=13, textColor=dark, spaceAfter=8),
        "note": ParagraphStyle("note", fontName="PETS", fontSize=8.2, leading=11, textColor=colors.HexColor("#566C73"), spaceAfter=9),
        "cell": ParagraphStyle("cell", fontName="PETS", fontSize=8, leading=10.5, textColor=dark, splitLongWords=True),
        "head": ParagraphStyle("head", fontName="PETSBold", fontSize=8, leading=10.5, textColor=colors.white, splitLongWords=True),
    }
    def p(value, style="body"):
        value=paper_value(value) if style in {"cell","head"} else text(value)
        return Paragraph(html.escape(value).replace("\n", "<br/>"), styles[style])
    title = "Supplementary analyses" if supplementary else "Design and reporting"
    story = [p("PETS-Pendulum", "title"), p(title, "h1"), p("Seven research questions. Shared Taxi / Connect Four reporting structure."),
             p("Evidence snapshot: 995 saved stores and 576,277 projected records. This report uses the fixed verified snapshot supplied for the December 2026 revision. Reporting alignment does not certify missing evidence or generalization beyond the evaluated subject.", "note")]
    def addtable(t):
        t=paper_view(t)
        story.append(p(t["id"] + ". " + t["title"], "h2"))
        n = len(t["columns"])
        weights = [1.] * n
        if n == 2:
            weights = [0.30, 0.70]
        elif n == 3:
            weights = [0.22, 0.34, 0.44]
        elif t["id"] == "T3" and n == 4:
            weights = [0.17, 0.10, 0.48, 0.25]
        elif t["id"] == "T1" and n == 4:
            weights = [.16, .15, .28, .41]
        elif t["id"] == "S6":
            weights = [1.3,1.2,1.65,1.3,1.05,.65,.75,.6,.7,.75,.85]
        elif t["id"] in {"S5", "S7"}:
            weights = [1.4 if i < min(3, n) else 1 for i in range(n)]
        elif t["id"] == "S16":
            weights = [1.3,1.15,.75,.6,.95,.8,.65,1.05,1.2]
        elif t["id"] == "S14" and n == 8:
            weights = [.6,1.55,1.05,1.2,1.25,.8,.85,.7]
        elif t["id"] == "S22":
            weights = [2.4,.65,.8,1.1]
        elif t["id"] == "S18" and n == 9:
            weights = [1.05, 1.6, .7, .8, .6, .75, .9, .85, 2.05]
        elif t["id"] == "S12" and n == 9:
            weights = [1.05, 1.15, 1.15, .45, .45, .85, 1.1, .7, .7]
        colwidths = [width * w / sum(weights) for w in weights]
        data = [[p(c, "head") for c in t["columns"]]]
        data += [[p(x, "cell") for x in row] for row in t["rows"]]
        if len(data) == 1:
            data.append([p("No eligible rows" if i == 0 else "", "cell") for i in range(n)])
        table = Table(data, colWidths=colwidths, repeatRows=1, hAlign="LEFT", splitByRow=1)
        table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), teal), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                  ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                                  ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                  ("LINEBELOW", (0, -1), (-1, -1), .4, colors.HexColor("#B9CDD0"))]))
        if t["id"] == "S18":
            table.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 3.5),
                                       ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
        story.append(table)
        if _note(t):
            story.append(p(_note(t), "note"))
        story.append(Spacer(1, 7))
    def addfigure(f):
        fp = Path(f["png_path"])
        from PIL import Image as PILImage
        with PILImage.open(fp) as im:
            iw, ih = im.size
        scale = min(width / iw, 530 / ih)
        story.extend([p(f["id"] + ". " + f["title"], "h2"), Image(str(fp), width=iw * scale, height=ih * scale), p(f["caption"], "note")])
    notes = findings(analysis, prefix_evidence)
    if not supplementary:
        story.append(p("Scope and measurement", "h1"))
        story.append(p("The primary Pendulum oracle uses finite full-horizon task return at or below -300. Normal horizon truncation alone is not failure. Common task outcomes, native decisions, selected matched-case outcomes and runtime observations retain separate denominators."))
        for t in tables:
            if t["id"].startswith("T"):
                addtable(t)
        story.append(PageBreak())
        for rq, title_, question, evidence in RQS:
            story.append(KeepTogether([p(rq + ". " + title_, "h1"), p(question), p(notes[rq]), p("Evidence: " + ", ".join(evidence) + ".", "note")]))
            if rq in {"RQ1", "RQ7"}:
                ids = ["F1"] if rq == "RQ1" else ["F2", "F3"]
                for f in figures:
                    if f["id"] in ids:
                        addfigure(f)
        story.append(p("Finalized scope and remaining optional evidence", "h1"))
        for gap in analysis["summary"]["remaining_publication_gaps"]:
            story.append(p(gap["issue"] + " " + gap["required_action"]))
        story.append(p("The package completes the supported saved-data Pendulum analyses. Selected counterfactual attribution uses recovered source-recorded matching verdicts, not newly replayed traces. APFD, exact end-to-end historical costs, independent-agent generalization and universal native-detector accuracy are not claimed. One optional MDPMorph held-out-detail extraction is separately identified.", "note"))
    else:
        story.append(p("Reading the tables", "h1"))
        story.append(p("T1-T5 are in the main report. S1-S23 preserve the reference table slots. Numeric zero is a measured value. A dash indicates an unavailable or inapplicable value; the status/notes explain why. Inconclusive and degenerate are separate states. The CSV/JSON files retain full precision, full identifiers and original machine labels. Supplementary native decisions are not silently pooled with the seven-framework common-endpoint cohort."))
        for t in tables:
            if t["id"].startswith("S"):
                addtable(t)
        story.append(PageBreak())
        for f in figures:
            if f["id"].startswith("SF") or f["id"].startswith("P"):
                addfigure(f)
        story.extend([p("Additional PETS-specific diagnostics", "h1"), p("The regenerated CEM-severity, same-case threshold-sensitivity and native-kill-decision panels remain in additional_pets/ with SVG/PDF/PNG and source CSV. They supplement rather than replace the shared seven-figure suite. No primary threshold was changed.")])
    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont("PETS", 7.5)
        canvas.setFillColor(colors.HexColor("#566C73"))
        canvas.drawString(37, A4[1]-24, "PETS-Pendulum")
        canvas.drawRightString(A4[0]-37, A4[1]-24, title)
        canvas.setStrokeColor(colors.HexColor("#B9CDD0"))
        canvas.line(37, A4[1]-31, A4[0]-37, A4[1]-31)
        canvas.line(37, 30, A4[0]-37, 30)
        canvas.drawString(37, 18, "Configuration contribution; not the combined manuscript")
        canvas.drawRightString(A4[0]-37, 18, str(doc.page))
        canvas.restoreState()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=37, rightMargin=37, topMargin=46, bottomMargin=43,
                            title="PETS-Pendulum: " + title, author="MBRL applicability study")
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def write_html(root, tables, figures, analysis, prefix_evidence=None):
    out = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>PETS-Pendulum publication</title>",
           "<style>body{font:15px/1.5 system-ui,sans-serif;color:#233c43;max-width:1200px;margin:30px auto;padding:0 20px}h1,h2,h3{color:#286a7d}table{border-collapse:collapse;width:100%;font-size:12px}th{background:#286a7d;color:white}th,td{padding:7px;text-align:left;vertical-align:top}tr:nth-child(even){background:#f2f7f6}.scroll{overflow:auto}figure{margin:30px 0}img{max-width:100%}summary{cursor:pointer} .note,figcaption{font-size:13px;color:#566c73}</style>",
           "<h1>PETS-Pendulum: harmonized publication reporting</h1><p>Seven research questions, five main tables, 23 supplementary tables and seven shared figure concepts. This fixed-snapshot contribution preserves configuration-specific endpoints and evidence limits.</p>"]
    notes = findings(analysis, prefix_evidence)
    for rq, title, question, evidence in RQS:
        out.append(f"<h2>{rq}. {html.escape(title)}</h2><p>{html.escape(question)}</p><p>{html.escape(notes[rq])}</p>")
    for f in figures:
        rel = Path(f["png_path"]).relative_to(root).as_posix()
        out.append(f"<figure><h3>{f['id']}. {html.escape(f['title'])}</h3><img src='{rel}' alt='{html.escape(f['title'], quote=True)}'><figcaption>{html.escape(f['caption'])}</figcaption></figure>")
    for t in tables:
        out.append(f"<details><summary>{t['id']}. {html.escape(t['title'])} ({len(t['rows'])} rows)</summary><div class='scroll'><table><thead><tr>" + "".join("<th>"+html.escape(c)+"</th>" for c in t["columns"]) + "</tr></thead><tbody>")
        for row in t["rows"]:
            out.append("<tr>"+"".join("<td>"+html.escape(text(v))+"</td>" for v in row)+"</tr>")
        out.append("</tbody></table></div><p class='note'>"+html.escape(_note(t))+"</p></details>")
    out.append("</html>")
    (root/"PETS_Publication_Review.html").write_text("\n".join(out), encoding="utf-8")


def build_package(analysis, comparison, root, *, reference=None, provenance=None, extras=None, prefix_evidence=None, design_evidence=None, emit=None):
    from harmonized_tables import build_tables
    from harmonized_figures import build_figures
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    emit = emit or (lambda *args, **kwargs: None)
    emit("Building the 28 shared publication table slots")
    additional=dict(design_evidence or {})
    additional.update(comparison=comparison, prefix_evidence=prefix_evidence or {})
    product = build_tables(analysis, additional=additional)
    tables = product["tables"]
    if [t["id"] for t in tables] != [f"T{i}" for i in range(1,6)] + [f"S{i}" for i in range(1,24)]:
        raise ValueError("Publication slot inventory differs from the recovered reference")
    (root/"tables").mkdir()
    (root/"full_precision").mkdir()
    for t in tables:
        save_rows(root/"tables"/(t["id"]+".csv"), t["columns"], t["rows"])
    dump(root/"tables"/"publication_tables.json", tables)
    for name, rows in analysis["tables"].items():
        save_dict_rows(root/"full_precision"/(name+".csv"), rows)
    for name in ("paired_FR_comparisons", "paired_FR_run_differences"):
        save_dict_rows(root/"full_precision"/("previous_exploratory_"+name+".csv"), comparison["tables"][name])
    emit("Rendering the seven shared figure slots")
    figures = build_figures(product, root/"figures")
    # Figure module returns a manifest; only local paths are used for PDF rendering.
    if isinstance(figures, dict):
        figures = figures["figures"]
    expected = {"F1","F2","F3","SF1","SF2","SF3","SF4"}
    if {f["id"] for f in figures} != expected:
        raise ValueError("Incomplete shared figure inventory")
    for f in figures:
        if "png_path" not in f:
            candidate = f.get("png") or f.get("files", {}).get("png") or f.get("outputs", {}).get("png", {}).get("path")
            if candidate is None:
                raise ValueError("Missing PNG path for " + f["id"])
            fp = Path(candidate)
            f["png_path"] = str(fp if fp.is_absolute() else root/"figures"/fp)
    emit("Writing the main PDF and LaTeX tables")
    write_pdf(root/"PETS_Pendulum_Design_and_Reporting.pdf", tables, figures, analysis, prefix_evidence=prefix_evidence)
    write_latex(root, tables, False)
    emit("Writing the supplementary PDF and LaTeX tables")
    write_pdf(root/"PETS_Pendulum_Supplementary.pdf", tables, figures, analysis, supplementary=True, prefix_evidence=prefix_evidence)
    write_latex(root, tables, True)
    write_html(root, tables, figures, analysis, prefix_evidence)
    dump(root/"PUBLICATION_TABLE_ALIGNMENT.json", product.get("alignment", []))
    dump(root/"RESEARCH_QUESTIONS.json", [{"id":r,"title":t,"question":q,"evidence":e} for r,t,q,e in RQS])
    dump(root/"SOURCE_PROVENANCE.json", provenance or {})
    dump(root/"REFERENCE_REPORTING_CONTRACT.json", reference or {})
    dump(root/"ANALYSIS.json", analysis)
    dump(root/"PRIOR_EXPLORATORY_COMPARISON.json", comparison)
    if design_evidence is not None:
        dump(root/"SOURCE_DEFINITION_SETTINGS.json", design_evidence)
    if prefix_evidence is not None:
        dump(root/"PREFIX_EVIDENCE.json", prefix_evidence)
        for key in ("run_prefix_rows", "prefix_summary_rows", "first_failure_physical_rows", "run_distinctness_rows"):
            save_dict_rows(root/"full_precision"/(key+".csv"), prefix_evidence[key])
    (root/"code").mkdir()
    for name in ("harmonized_tables.py", "harmonized_figures.py", "harmonized_reports.py", "run_local.py", "snapshot_worker.py", "report_runtime.py", "derive_prefixes.py"):
        p=Path(__file__).resolve().parent/name
        if p.is_file():
            (root/"code"/name).write_bytes(p.read_bytes())
    (root/"Figures.tex").write_text("% Requires graphicx. Include the desired panels in your manuscript.\n" + "\n".join(
        "\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{figures/"+f["outputs"]["pdf"]["path"]+"}\n\\caption{"+f["id"]+". "+f["title"]+". Full interpretation and denominators are in the figure manifest.}\n\\end{figure}\n" for f in figures), encoding="utf-8")
    if extras:
        for name, raw in extras.items():
            rel=Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Unsafe supplementary asset name")
            p=root/"additional_pets"/rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
    readme = """PETS-Pendulum: harmonized publication contribution

Open PETS_Pendulum_Design_and_Reporting.pdf first, then PETS_Pendulum_Supplementary.pdf.
The HTML review contains all seven figure slots and expandable full tables.
T1-T5 and S1-S23 match the recovered Taxi / Connect Four conceptual reporting slots.
The main and supplementary LaTeX files use longtable, array and booktabs.
All seven shared figures have PNG (600 dpi), SVG, PDF and their source-data CSV.
full_precision/ retains the saved analytical tables, including previous exploratory tests.
additional_pets/ preserves the extra return/threshold plots from the earlier PETS review.

Scope: fixed verified PETS snapshot, not new experiments or newly read Drive outcomes.
The generator never touches original evidence, checkpoints or collector locks.
Common task outcomes, native alarms, selected paired cases and cost scopes remain separate.
Native alarms are not automatically correct detections. Missing values are not zero.
Seven common-endpoint frameworks are not a universal all-18 ranking.
No new statistical family, pairing assumption, significance test or threshold is adopted.
APFD, exact historical TTF, complete end-to-end runtime and full RNG-matched causal
attribution remain unavailable where their evidence is missing. No original result is overwritten.
See CLAIM_LIMITATIONS.md for remaining claim-level decisions and source scope.
"""
    (root/"README.txt").write_text(readme, encoding="utf-8")
    limitation_lines=["# Remaining publication claims", "", "The common reporting layout is complete. This does not certify all scientific claims.", ""]
    for g in analysis["summary"]["remaining_publication_gaps"]:
        limitation_lines.extend(["## "+g["id"], "", g["issue"], "", g["required_action"], ""])
    (root/"CLAIM_LIMITATIONS.md").write_text("\n".join(limitation_lines), encoding="utf-8")
    summary={"version":VERSION,"reporting_alignment_complete":True,"main_tables":5,"supplementary_tables":23,"shared_figures":7,"research_questions":7,
             "frameworks_visible":18,"new_experiments_started":False,"original_locks_released":0,"source_results_modified":False,
             "primary_oracle_changed":False,"new_significance_tests_performed":False,"publication_ready":False,
             "all_claims_finalized":False,"snapshot_stores":analysis["summary"]["stores_summarized"],
             "snapshot_records":analysis["summary"]["records_summarized"],"analysis_sha256":sha(canonical(analysis)),
             "comparison_sha256":sha(canonical(comparison)),"python":platform.python_version(),
             "rendering_packages":{package: importlib.metadata.version(package) for package in ("matplotlib", "reportlab", "numpy", "Pillow")},
             "prefix_evidence_included":prefix_evidence is not None,
             "rendering_scope":"Regenerated fixed-snapshot publication views; no live campaign revalidation"}
    dump(root/"PUBLICATION_STATUS.json", summary)
    emit("Hashing the completed publication artifacts")
    members=[]
    for p in sorted(root.rglob("*")):
        if p.is_file():
            raw=p.read_bytes()
            members.append({"path":p.relative_to(root).as_posix(),"bytes":len(raw),"sha256":sha(raw)})
    dump(root/"MANIFEST.json", {"version":VERSION,"files":members,"scope":"All artifacts except this manifest and its enclosing ZIP"})
    target=root.parent/"PETS_Pendulum_Harmonized_Publication_v1.zip"
    if target.exists():
        raise FileExistsError("A prior package already exists; select a new run directory")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("Generated package CRC check failed")
    emit("Harmonized publication package complete", bytes=target.stat().st_size)
    return {"package":str(target),"directory":str(root),"summary":summary,"tables":len(tables),"figures":len(figures)}
