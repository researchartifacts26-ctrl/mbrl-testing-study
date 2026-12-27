"""Build CartPole paper/Sup1/Sup2 contributions from audited existing evidence.

Presentation only: tables and figures read the reproducible analysis CSVs.
Narrative observations refer to this checksum-pinned evidence version and were
reconciled against those outputs. This script does not change experimental stores.
"""
from __future__ import annotations
import argparse
import html
import json
import math
import os
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

from cartpole_adapter import FRAMEWORKS, COMMON_FRAMEWORKS, PRIMARY_LABELS, CAMPAIGN_ID, EXPECTED_ARCHIVE_SHA256, DRIVE_ARCHIVE, write_json

TEAL = "#478D89"
DARK = "#285D5A"
PALE = "#E9F3F1"
LIGHT = "#A9CECA"
GREY = "#66736F"
COLORS = ["#2D6F6A", "#6DABA6", "#9AB8AE", "#486C79"]
FW_ORDER = ["QD-Testing", "MDPFuzz", "GMBT", "CureFuzz"]
CONTROLLERS = ["declared_mcts25", "historical_head"]
CTRL = {"declared_mcts25": "MCTS (25 simulations)", "historical_head": "Policy head"}
SHORTCTRL = {"declared_mcts25": "MCTS", "historical_head": "Head"}
CONDITIONS = ["clean", "sham", "dynamics_action_swap", "reward_sign", "value_sign", "planner_discount_zero"]
COND = {"clean": "Clean", "sham": "Sham", "dynamics_action_swap": "Dynamics swap", "reward_sign": "Reward sign", "value_sign": "Value sign*", "planner_discount_zero": "Zero discount"}
LABEL = {"cart_left_boundary": "Cart left boundary", "cart_right_boundary": "Cart right boundary", "pole_fall_left": "Pole fall left", "pole_fall_right": "Pole fall right"}


def display_fw(s):
    return {"pi-Fuzz": "π-Fuzz", "muPRL": "μPRL"}.get(str(s), str(s))


def missing(v):
    return v is None or isinstance(v, (float, np.floating)) and not math.isfinite(v)


def num(v, digits=2, percent=False):
    if missing(v):
        return "—"
    v = float(v) * (100 if percent else 1)
    return f"{v:,.{digits}f}"


def integer(v):
    return num(v, 0)


def probability(v):
    if missing(v):
        return "—"
    return f"{v:.2e}" if v < .001 else f"{v:.4f}"


def interval(mean, low, high, percent=False, digits=2):
    return f"{num(mean, digits, percent)} [{num(low, digits, percent)}, {num(high, digits, percent)}]"


def _df(path):
    return pd.read_csv(path, keep_default_na=True)


def load(data, native, fault):
    result = {}
    for stem in ("job_metrics", "common_failure_rates", "efficiency", "stability", "failure_diversity", "tester_costs", "statistics_all_pairs", "diagnostics", "separate_role_outcomes", "execution_coverage"):
        result[stem] = _df(Path(data) / (stem + ".csv"))
    for path in Path(native).glob("*.csv"):
        result[path.stem] = _df(path)
    for path in Path(fault).glob("*.csv"):
        result[path.stem] = _df(path)
    result["analysis_audit"] = json.loads((Path(data) / "analysis_audit.json").read_text())
    result["native_audit"] = json.loads((Path(native) / "native_audit.json").read_text())
    result["fault_audit"] = json.loads((Path(fault) / "fault_audit.json").read_text())
    return result


def build_figures(d, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#263E3B", "text.color": "#263E3B",
                         "axes.titleweight": "normal", "axes.edgecolor": "#9DAEAA", "grid.color": "#E1EAE7",
                         "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42})
    jobs = d["job_metrics"]
    rates = d["common_failure_rates"]
    saved = []
    def save(fig, name, caption):
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(out / (name + ".svg"), bbox_inches="tight")
        fig.savefig(out / (name + ".png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append({"id": name, "caption": caption, "png": out / (name + ".png")})
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.7), sharex=True, sharey=True)
    for ax, controller in zip(axes, CONTROLLERS):
        for i, fw in enumerate(FW_ORDER):
            runs = jobs[(jobs.controller == controller) & (jobs.framework == fw) & (jobs.condition == "clean")].sort_values("tester_rep")
            r = rates[(rates.controller == controller) & (rates.framework == fw) & (rates.condition == "clean") & (rates.metric == "fr")].iloc[0]
            ax.scatter(100 * runs.fr, i + np.linspace(-.14, .14, len(runs)), color=LIGHT, s=22, zorder=2)
            ax.errorbar(100 * r["mean"], i, xerr=np.array([[r["mean"] - r.ci_low], [r.ci_high - r["mean"]]]) * 100,
                        fmt="o", color=DARK, capsize=4, lw=1.6, markersize=5, zorder=3)
        ax.set_yticks(range(4), FW_ORDER)
        ax.set_xlim(0, 103)
        ax.set_ylim(3.5, -.5)
        ax.set_xlabel("Physical task failure rate (%)")
        ax.set_title(CTRL[controller])
        ax.grid(axis="x", zorder=0)
    fig.tight_layout()
    save(fig, "CP_F1_Clean_Failure_Rates", "Clean-condition failure rates. Light points show ten tester repetitions; dark points and bars show the equal-weight mean and 95% run-bootstrap interval. Each run contains 500 eligible episodes. The two controller profiles are separate cohorts, not independently trained agents.")
    curves = d["curves"]
    curves = curves[curves.condition == "clean"]
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), sharex=True, sharey=True)
    for ax, controller in zip(axes, CONTROLLERS):
        for fw, color, linestyle in zip(FW_ORDER, COLORS, ["-", "--", "-.", ":"]):
            v = curves[(curves.controller == controller) & (curves.framework == fw)]
            piv = v.pivot(index="charged_execution", columns="tester_rep", values="cumulative_failures")
            if len(piv) != 500 or piv.shape[1] != 10 or piv.isna().any().any():
                raise ValueError("Incomplete clean discovery curve")
            ax.plot([0, *piv.index], [0, *piv.mean(axis=1)], label=fw, color=color, linestyle=linestyle, lw=1.8)
        ax.axvline(300, color=GREY, lw=.8, alpha=.6)
        ax.set_title(CTRL[controller]); ax.set_xlim(0, 500); ax.set_ylim(0, 500)
        ax.set_xlabel("Charged physical executions"); ax.grid(alpha=.7)
    axes[0].set_ylabel("Mean cumulative physical failures")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "CP_F2_Failure_Discovery", "Failure discovery over the actual charged-execution order. Curves average ten clean runs at every index; the vertical line marks the 300-execution prefix. Repeated physical failures are not counted as distinct underlying defects. No missing suffix is extrapolated.")
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), sharey=True)
    for ax, controller in zip(axes, CONTROLLERS):
        for i, fw in enumerate(FW_ORDER):
            values = jobs[(jobs.controller == controller) & (jobs.framework == fw) & (jobs.condition == "clean")].recorded_execution_seconds / 60
            q = np.quantile(values, [.25, .5, .75])
            ax.errorbar(q[1], i, xerr=np.array([[q[1]-q[0]], [q[2]-q[1]]]), fmt="o", color=TEAL, capsize=4)
        ax.set_yticks(range(4), FW_ORDER); ax.set_ylim(3.5, -.5); ax.set_title(CTRL[controller])
        ax.set_xlim(0, None); ax.set_xlabel("Recorded execution time per run (min)"); ax.grid(axis="x")
    fig.tight_layout()
    save(fig, "CP_F3_Execution_Cost", "Recorded execution time for clean common-task runs: median and interquartile range across ten repetitions. Panels have different horizontal scales. The clock excludes shared training, generator fitting, persistence and missing interruption/recovery time; it is not total campaign duration.")
    div = d["failure_diversity"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), sharey=True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("softteal", ["#F4F8F7", "#B5D8D2", "#4C8B86"])
    for ax, controller in zip(axes, CONTROLLERS):
        sub = div[(div.controller == controller) & (div.condition == "clean")]
        matrix = sub.pivot(index="framework", columns="failure_type", values="run_mean_rate").loc[FW_ORDER, PRIMARY_LABELS].to_numpy() * 100
        ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", color="#173F3A" if matrix[i,j]<70 else "white", fontsize=9)
        ax.set_yticks(range(4), FW_ORDER); ax.set_xticks(range(4), ["Cart\nleft", "Cart\nright", "Pole\nleft", "Pole\nright"])
        ax.set_title(CTRL[controller]); ax.spines[["left", "bottom"]].set_visible(False)
    fig.tight_layout()
    save(fig, "CP_F4_Failure_Types", "Mean episode-level rates (%) of the four physical failure labels in clean runs. Each cell uses all eligible episodes as denominator, not only failures. Multiple physical labels are permitted. A zero cell is an observed zero, not proof that the failure type is impossible.")
    panel = d["fault_validation_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.8), sharex=True, sharey=True)
    fault_names = CONDITIONS[2:]
    for ax, controller in zip(axes, CONTROLLERS):
        sub = panel[(panel.controller == controller) & panel.condition.isin(fault_names)].set_index("condition").loc[fault_names]
        for shift, col, label, color in [(-.22, "internal_changed", "Local computation changed", LIGHT), (0, "action_changed_recorded", "Recorded action change", TEAL), (.22, "new_failure", "New physical failure", DARK)]:
            ax.barh(np.arange(4)+shift, sub[col], height=.2, label=label, color=color)
        ax.set_yticks(range(4), [COND[x] for x in fault_names]);ax.set_ylim(3.6,-.6);ax.set_xlim(0, 21)
        ax.set_xticks([0,5,10,15,20]);ax.set_xlabel("Pairs out of 20");ax.set_title(CTRL[controller]);ax.grid(axis="x",alpha=.4)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(.5,-.43))
    fig.tight_layout()
    save(fig, "CP_F5_Fixed_Input_Effects", "Fixed-input validation panel, not framework-generated detections. Each condition has 20 pairs. *Value sign is a generic value-head diagnostic, not classified as MBRL-specific in the source. Local/action changes are retained instrumentation comparisons; physical failure transitions are recomputed from the two saved outcomes and checked against final states.")
    write_json(out / "figure_inventory.json", [{k:str(v) for k,v in x.items() if k!="png"} for x in saved])
    return saved


class Report:
    def __init__(self, title, stem, out):
        self.title, self.stem, self.out = title, stem, Path(out)
        self.items = []
    def heading(self, title, level=1): self.items.append(("heading", title, level))
    def paragraph(self, text): self.items.append(("paragraph", text))
    def table(self, key, caption, columns, rows, note="", widths=None, source=""):
        self.items.append(("table", {"key":key,"caption":caption,"columns":columns,"rows":rows,"note":note,"widths":widths,"source":source}))
    def figure(self, fig): self.items.append(("figure", fig))
    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        md = [f"# {self.title}", "", "Cartpole_Muzero · Evidence snapshot: 21 December 2026", ""]
        tex = [r"\documentclass[10pt,a4paper]{article}",r"\usepackage[margin=18mm]{geometry}",r"\usepackage{booktabs,longtable,array,graphicx,xcolor,float}",r"\usepackage[T1]{fontenc}",r"\setlength{\tabcolsep}{2pt}",r"\definecolor{softteal}{HTML}{E9F3F1}",r"\begin{document}",r"\section*{"+latex_escape(self.title)+"}"]
        styles = make_styles()
        story = [Paragraph(html.escape(self.title), styles["title"]), Spacer(1,8), Paragraph("Cartpole_Muzero | Evidence snapshot: 21 December 2026", styles["small"]), Spacer(1,14)]
        table_dir = self.out / "tables"; table_dir.mkdir(exist_ok=True)
        width = A4[0] - 100
        for item in self.items:
            if item[0] == "heading":
                _, text, level = item
                md += ["#"*(level+1)+" "+text, ""]
                tex += [(r"\subsection*{" if level==1 else r"\subsubsection*{")+latex_escape(text)+"}"]
                story.append(Paragraph(html.escape(text), styles["heading" if level==1 else "subheading"]))
            elif item[0] == "paragraph":
                text = item[1]; md += [text, ""]; tex += [latex_escape(text)+"\n"]
                story.append(Paragraph(html.escape(text), styles["body"]))
            elif item[0] == "figure":
                fig = item[1]
                path = Path(fig["png"])
                md += [f"![{fig['id']}](figures/{path.name})", "", f"{fig['id']}. {fig['caption']}", ""]
                tex += [r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{figures/"+path.with_suffix(".pdf").name+r"}\caption{"+latex_escape(fig["caption"])+r"}\end{figure}"]
                from PIL import Image as PILImage
                im = PILImage.open(path); h = width * im.height / im.width
                story.append(KeepTogether([Image(str(path),width=width,height=h), Paragraph(html.escape(fig["id"]+". "+fig["caption"]),styles["small"]), Spacer(1,10)]))
            else:
                t = item[1]
                rows = [[str(v) for v in row] for row in t["rows"]]
                frame = pd.DataFrame(rows, columns=t["columns"])
                frame.to_csv(table_dir / (t["key"]+".csv"),index=False)
                table_md = markdown_table(t["columns"],rows)
                md += [f"### {t['key']}. {t['caption']}", "", table_md, "", t["note"], "", "Source: "+t["source"], ""]
                (table_dir / (t["key"]+".md")).write_text(f"# {t['caption']}\n\n{table_md}\n\n{t['note']}\n\nSource: {t['source']}\n")
                widths = t["widths"] or [1/len(t["columns"])]*len(t["columns"])
                widths = [x/sum(widths) for x in widths]
                colspec = "".join(r">{\raggedright\arraybackslash}p{"+f"{x*.94:.4f}"+r"\linewidth}" for x in widths)
                block = [r"\begingroup\footnotesize",r"\begin{longtable}{"+colspec+"}",r"\caption{"+latex_escape(t["caption"])+r"}\label{tab:"+t["key"]+r"}\\", r"\toprule", " & ".join(latex_escape(x) for x in t["columns"])+r"\\\midrule\endfirsthead", " & ".join(latex_escape(x) for x in t["columns"])+r"\\\midrule\endhead"]
                # Braces prevent leading '[' values being parsed as row spacing.
                block += [" & ".join("{"+latex_escape(v)+"}" for v in row)+r"\\" for row in rows]
                block += [r"\bottomrule\end{longtable}",latex_escape(t["note"]+" Source: "+t["source"])+r"\par\endgroup"+"\n"]
                table_tex = "\n".join(block)
                (table_dir / (t["key"]+".tex")).write_text(table_tex+"\n")
                tex += [table_tex]
                story += [Paragraph(html.escape(t["key"]+". "+t["caption"]),styles["caption"])]
                table_data = [[Paragraph(html.escape(str(v)),styles["cell_header"]) for v in t["columns"]]]
                table_data += [[Paragraph(html.escape(v),styles["cell"]) for v in row] for row in rows]
                tab = Table(table_data, colWidths=[width*x for x in widths], repeatRows=1, hAlign="LEFT")
                tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(PALE)),("VALIGN",(0,0),(-1,-1),"TOP"),
                                         ("LINEBELOW",(0,0),(-1,0),.65,colors.HexColor(TEAL)),("LINEBELOW",(0,-1),(-1,-1),.4,colors.HexColor(TEAL)),
                                         ("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                                         ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7FAF9")])]))
                story += [tab, Spacer(1,5),Paragraph(html.escape(t["note"]),styles["small"]),Paragraph(html.escape("Source: "+t["source"]),styles["small"]),Spacer(1,12)]
        tex.append(r"\end{document}")
        (self.out / (self.stem+".md")).write_text("\n".join(md),encoding="utf-8")
        (self.out / (self.stem+".tex")).write_text("\n".join(tex),encoding="utf-8")
        doc=SimpleDocTemplate(str(self.out/(self.stem+".pdf")),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=45,bottomMargin=48,
                              title=self.title,author="CartPole evidence report",pageCompression=1)
        def footer(canvas, doc):
            canvas.setFont("CPSerif",8);canvas.setFillColor(colors.HexColor(GREY))
            canvas.drawString(50,28,"CartPole–MuZero | Existing-evidence analysis")
            canvas.drawRightString(A4[0]-50,28,str(doc.page))
        while story and isinstance(story[-1], Spacer):
            story.pop()
        doc.build(story,onFirstPage=footer,onLaterPages=footer)


def make_styles():
    fontdir = Path(matplotlib.get_data_path())/"fonts/ttf"
    if "CPSerif" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("CPSerif",str(fontdir/"DejaVuSerif.ttf")))
        pdfmetrics.registerFont(TTFont("CPSerifBold",str(fontdir/"DejaVuSerif-Bold.ttf")))
    return {"title":ParagraphStyle("title",fontName="CPSerifBold",fontSize=17,leading=22,textColor=colors.HexColor(DARK)),
            "heading":ParagraphStyle("heading",fontName="CPSerifBold",fontSize=12,leading=16,spaceBefore=13,spaceAfter=7,keepWithNext=True),
            "subheading":ParagraphStyle("subheading",fontName="CPSerifBold",fontSize=10,leading=14,spaceBefore=9,spaceAfter=5,keepWithNext=True),
            "body":ParagraphStyle("body",fontName="CPSerif",fontSize=9.3,leading=13.2,spaceAfter=7),
            "small":ParagraphStyle("small",fontName="CPSerif",fontSize=7.5,leading=10.2,spaceAfter=4),
            "caption":ParagraphStyle("caption",fontName="CPSerifBold",fontSize=9,leading=12,spaceBefore=8,spaceAfter=5,keepWithNext=True),
            "cell":ParagraphStyle("cell",fontName="CPSerif",fontSize=7.6,leading=10.2,splitLongWords=True),
            "cell_header":ParagraphStyle("cell_header",fontName="CPSerifBold",fontSize=7.6,leading=10.2)}


def latex_escape(text):
    replacements={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}",
                  "μ":r"\ensuremath{\mu}","µ":r"\ensuremath{\mu}","π":r"\ensuremath{\pi}","δ":r"\ensuremath{\delta}","×":r"\ensuremath{\times}","≤":r"\ensuremath{\leq}","≥":r"\ensuremath{\geq}","→":r"\ensuremath{\to}","−":"-","—":"---","–":"--","°":r"\ensuremath{^\circ}"}
    result = "".join(replacements.get(c,c) for c in str(text))
    result = result.replace(r"\_",r"\_\allowbreak{}").replace("/",r"/\allowbreak{}")
    return re.sub(r"\b[0-9a-fA-F]{32,}\b",lambda m:r"\allowbreak{}".join(m[0][i:i+8] for i in range(0,len(m[0]),8)),result)


def markdown_table(columns, rows):
    escape=lambda x:str(x).replace("|",r"\|").replace("\n"," ")
    return "\n".join(["| "+" | ".join(map(escape,columns))+" |","| "+" | ".join(["---"]*len(columns))+" |", *["| "+" | ".join(map(escape,row))+" |" for row in rows]])


def fr_table(d):
    rows=[]
    for controller in CONTROLLERS:
        for fw in FW_ORDER:
            r=d["common_failure_rates"].query("controller==@controller and framework==@fw and condition=='clean' and metric=='fr'").iloc[0]
            rows.append([SHORTCTRL[controller],fw,num(r["mean"],percent=True),f"[{num(r.ci_low,percent=True)}, {num(r.ci_high,percent=True)}]", "10 / 5,000"])
    return rows


def create_paper(d,out,figures):
    r=Report("CartPole–MuZero: main-paper contribution","Cartpole_Muzero_Paper_Contribution",out)
    r.paragraph("This is a configuration-specific insertion package. Table and figure labels beginning CP are local labels for manuscript integration. It does not replace the combined seven-configuration Results and Discussion. The reported observations come from the completed review-v3 evidence export, not from new experimental runs.")
    r.heading("RQ1 and RQ3 contribution: failure exposure")
    r.paragraph("Four frameworks had compatible clean task episodes under each controller profile: QD-Testing, MDPFuzz, GMBT and CureFuzz. Each framework contributed ten tester repetitions of 500 eligible episodes. Indago was blocked by a missing checkpoint-compatible training-history artifact. The remaining procedures use native units that are not pooled with the common initial-state episode cohort.")
    r.table("CP-P1","Clean task failure rates by controller profile.",["Profile","Framework","Mean FR (%)","95% CI (%)","Runs / episodes"],fr_table(d),
            "FR is the percentage of eligible episodes with a physical cart-position or pole-angle violation. Means give each repetition equal weight. Intervals resample tester repetitions and are conditional on the saved checkpoint. The policy-head profile is a separate controller ablation, not a separately trained model-free RL baseline.",[.13,.22,.17,.28,.20],"common_failure_rates.csv; job_metrics.csv")
    r.paragraph("Under 25-simulation MCTS, QD-Testing had the highest observed mean FR (96.04%), followed by GMBT (91.70%), MDPFuzz (79.64%) and CureFuzz (56.28%). All six exact pairwise comparisons were significant after Holm correction within this controller profile. Under the policy-head profile, GMBT had the highest observed mean (79.80%), but its differences from QD-Testing and MDPFuzz were not significant. These comparisons concern the evaluated tester runs on one saved checkpoint; they do not estimate variation across trained agents.")
    r.figure(figures[0])
    r.heading("RQ2: failure-discovery efficiency")
    r.paragraph("Every clean common-task run exposed a physical failure. The median first-failure position was one charged execution for all four frameworks in both profiles. The range was one to three executions, except CureFuzz under the policy head, where it was one to four. QD-Testing and GMBT under MCTS found a failure on the first execution in every repetition. The 300- and 500-execution prefix results and recorded execution-time values are provided in Supplementary 2. Execution-time values exclude unallocated setup and recovery work and are not total time to discovery.")
    r.figure(figures[1])
    r.heading("RQ4 and RQ5: recorded cost and repeated-run variation")
    cost=d["tester_costs"].query("condition=='clean' and controller=='declared_mcts25' and framework in @FW_ORDER")
    lo=cost.median_active_seconds_lower_bound.min()/60;hi=cost.median_active_seconds_lower_bound.max()/60
    r.paragraph(f"For the four common-task frameworks under MCTS, median recorded active time ranged from {lo:.1f} to {hi:.1f} minutes per clean run. These values are lower bounds for recorded job segments, not elapsed campaign duration. QD-Testing repetition 3 and GMBT repetition 3 have recorded timing gaps. Native learning costs use different units and are reported separately. Run-level standard deviations and ranges describe tester variation on the fixed checkpoint, not training stability.")
    r.heading("RQ6: observable failure types")
    r.paragraph("Left cart-boundary violations dominated the clean failures. Under MCTS, a small number of episodes also had a left pole-angle violation. No right cart-boundary or right pole-angle violation was observed in the common clean cohort. Under the policy-head profile, all recorded common-task failure labels were left cart-boundary violations. These are observable failure types, not counts of distinct defects.")
    r.heading("RQ7: selected component perturbations")
    r.paragraph("The independent validation panel used 20 fixed inputs per controller. Under MCTS, the three MBRL-specific perturbations changed the targeted computation and recorded actions in every pair, but produced no new physical failure in this panel. Seventeen clean episodes already failed. The generic value-sign diagnostic produced three new failures. Sham did not change the recorded actions or outcomes. These checks establish observed perturbation effects on the panel, not framework detections.")
    r.paragraph("Clean and injected search runs use condition-dependent tester seeds. They had no exact input overlap, including clean versus sham. Their FR differences therefore combine different selected inputs with different subject conditions. The exported generated-case counterfactual annotations refer to clean-control artifacts that are absent from this review ZIP. Their labels are retained for traceability but are not reported as independently verified matched fault detections.")
    r.heading("Native outcomes and interpretation limits")
    r.paragraph("Terminal execution and a valid native decision remain distinct. All 70 DLBT jobs have an overall inconclusive status, but their final goal-level results include 11 detected differences out of 280 goals. CUSUM-RL has one inconclusive dataset-level result. GMBT used the saved corrected-guidance variant; MDPMorph evaluated MR2, MR4 and MR5. These CartPole implementations must not inherit different limitations from other configurations. The full native ledger retains all 18 frameworks and their actual decision units.")
    r.paragraph("The compact export preserves physical-state summaries and final states, not complete raw trajectories or private RNG states. This audit verifies archive integrity, retained endpoint consistency and saved calculations. It does not certify every original implementation against its upstream version or independently replay the experiments. APFD/APFDc and general native fault-detection accuracy are unavailable from the supplied evidence.")
    r.save()


def create_sup1(d,out):
    r=Report("Supplementary 1: CartPole–MuZero contribution","Cartpole_Muzero_Supplementary_1_Contribution",out)
    r.paragraph("Use this contribution to update S1.4, the CartPole entries in S2/S3/S5, the framework implementation subsections, and the execution-record section of the supplied Supplementary 1. Existing settings are retained where verified. Final execution coverage belongs in Supplementary 2. No settings or numerical results are transferred from Taxi, Connect-4 or another configuration.")
    settings=[
        ["Reporting ID / campaign","Cartpole_Muzero / "+CAMPAIGN_ID],
        ["Environment and inputs","CartPole-v1; four physical-state values; two discrete actions; initial-state bounds [-0.05, 0.05] in each dimension; horizon 500."],
        ["Checkpoint provenance","Saved checkpoint expected SHA-256: 809d2ecc76e1227c3047343105e642c7d4babf9d058e561cffcd9b7b701560cd. The binary checkpoint is not in this review ZIP and was not independently loaded here."],
        ["Policy-head controller","historical_head: initial policy-logit argmax without MCTS. It uses the same saved base subject, not a separately trained model-free baseline."],
        ["MCTS controller","declared_mcts25: 25 simulations; discount 0.99; PUCT base 19,652 and initial constant 1.25; temperature 0; evaluation root noise disabled. This is a declared profile, not recovered historical search metadata."],
        ["Testing budget","Ten tester repetitions; main cap 500 charged physical executions; predeclared prefix 300; base seed 20261110. Native procedures have separate units and budgets."],
        ["Conditions","Clean, sham, dynamics action swap, reward sign, value sign, zero planning discount. Historical-head tester jobs use clean only; its inactive/sham checks occur in the independent validation panel."],
        ["Run-level analysis","Saved identities declare independent tester trials, conditional on one fixed subject. Matching repetition labels are not evidence of paired runs. Condition is included in the tester-seed construction."],
        ["Recorded clean runtime profile","CPU, one Torch thread, float32; Intel Xeon CPU 2.20 GHz / AVX512; recorded Torch 2.14.1+cu130, NumPy 2.4.6, SciPy 1.16.3. These are experimental metadata, not this reporting environment's versions."]]
    r.heading("S1.4 — Agent, task and controller settings")
    r.table("CP-S1","Verified CartPole settings and provenance.",["Item","CartPole setting"],settings,
            "The configuration and identity records are verified as retained evidence. Expected binary-checkpoint identity is a provenance declaration; the omitted binary is not claimed to have been inspected.",[.23,.77],"metadata/inputs/parallel_runner/invocations/.../configuration.json; metadata/inputs/campaign_identity.json; job_metrics.json")
    r.heading("Task oracle and failure taxonomy")
    r.paragraph("A physical failure occurs when a post-transition float64 physical state has |x| > 2.4 or |theta| > 12π/180. The inequalities are strict. Reaching the 500-step horizon without a violation is survival, not failure. Labels preserve direction: cart_left_boundary, cart_right_boundary, pole_fall_left and pole_fall_right. Each label is counted at most once per episode; labels can overlap. Return below 350 is a separate diagnostic. Invalid actions, process errors and incomplete or disagreeing outcomes are not silently coded as successful episodes.")
    r.paragraph("The common cohort contains fresh, eligible initial-state policy episodes with a resolved physical outcome. Charged probes remain in the execution order. Cached or nonfresh results do not create new physical executions. Native paired, attacked, setup/suffix, property and population units are reported separately. The review export was produced by reducing stored physical trajectories. The current audit verifies the retained summaries against saved truth and independently checks final-state thresholds. It does not reconstruct all omitted intermediate states.")
    r.heading("S2 — Evaluated framework variants")
    r.paragraph("The following entries describe the archived implementation and its observed prerequisites. They are not a claim of exact equivalence to every original paper or current upstream repository. Source file, symbol and checksum are supplied for each framework in native_fidelity_all18.csv. Native fitting or continuation is part of the evaluated procedure; none was rerun for this report.")
    for _,x in d["native_fidelity_all18"].iterrows():
        r.heading(display_fw(x.framework),2)
        r.paragraph("Evaluated procedure: "+x.evaluated_variant+". "+x.retained_or_adapted_procedure+".")
        r.paragraph("Reporting unit: "+x.claim_and_denominator+". Limit: "+x.restriction_or_omission)
    r.heading("S3 — Fault operators and validation")
    r.table("CP-S2","Evaluated component perturbations.",["Condition","Target / change","Scope"],[
        ["Dynamics swap","Swap action 0 and 1 at the recurrent-model input.","MBRL-specific; inactive without recurrent search."],
        ["Reward sign","Reverse the categorical reward support.","MBRL-specific learned-reward diagnostic; inactive in the policy-head action path."],
        ["Value sign","Reverse the categorical value support.","Generic value-head diagnostic; not labelled MBRL-specific in the source."],
        ["Zero discount","Replace the planning discount by zero.","MBRL-specific planning diagnostic; inactive without search."],
        ["Sham","Instrumentation/control without the corrupting change.","Control; does not establish a negative reference for every native claim."]],
        "Only the evaluated conditions are reported. Optional operators defined in the source but absent from this campaign are not added. Target use, local change, action change and new task failure are distinct checks.",[.18,.40,.42],"subject.py: FAULTS, TracedModel, Subject.act; campaign.py: validate_panel")
    r.paragraph("The fixed-input validation panel has 20 inputs per controller and six conditions, including clean and sham. The 240 pair rows and 40 saved clean-control rows refer to 240 distinct episode IDs, because clean controls are reused. The retained input ID, exact initial state, controller and seed match across each pair. Physical outcome transitions are recomputed from the exported arms. Internal, action and root-search differences are saved comparison outputs; the full arrays and private RNG states are not available for a fresh replay.")
    r.paragraph("Framework-generated clean and injected search runs are not paired at input level. The condition contributes to the tester RNG seed, and exact input overlap is zero. Generated-case counterfactual annotations also name separate clean-control artifacts that are missing from the review export. Those annotations are preserved but excluded from independently verified matched-failure estimates. This is an evidence-access limitation, not a zero detection result.")
    r.heading("S4 — Analysis and replication conventions")
    r.paragraph("FR is computed separately for each eligible repetition, then averaged with equal run weights. Confidence intervals use 10,000 bootstrap resamples of the tester repetitions, with base seed 20261221 and a deterministic group-specific seed derived by the reporting code. Constant observed samples are shown without an interval; resampling a constant does not quantify uncertainty beyond that sample. Sample standard deviations use n−1 degrees of freedom.")
    r.paragraph("The main clean comparisons include all four compatible frameworks in each controller profile. The pairwise test follows the supplied Supplementary 1 protocol: a two-sided exact independent-label permutation test using the absolute difference in mean FR. All 184,756 allocations of 20 runs into two groups of ten are enumerated. Cliff's δ and the mean difference are reported as A minus B. Holm correction covers all six pairs within each controller and endpoint; the two profile-specific omnibus Kruskal–Wallis tests form a separate two-test Holm family. The 300-execution analysis is a declared-prefix sensitivity and has its own stated families. Exchangeability under the null is an analysis assumption, conditional on the fixed checkpoint and recorded execution conditions. Tests are not paired merely because repetition numbers match.")
    r.paragraph("TTF-tests uses the charged physical-execution index. Runs without an event would be censored at their observed exposure; none of the clean common-task runs is censored. Prefix FR includes only eligible outcomes inside the actual first 300 or 500 charged executions and is unavailable if the run did not reach the prefix. TTF-time sums recorded execution wall time up to the first failure. It excludes shared setup, fitting, persistence and unallocated interruption/recovery time. It is a recorded execution-time measure, not total discovery latency.")
    r.paragraph("Computational cost retains recorded job-active segments, generation/fitting, execution, inference, environment and persistence components. Inference/environment times are children of execution time and must not be added to that parent again. Parallel worker time is not campaign elapsed wall time. Native training records are separately scoped; native evaluation caches were not scanned by the exporter, so complete native costs are not claimed.")
    r.paragraph("The adapter verifies every review unit and payload checksum, the frozen identities and HEADs, source-record order and record counts. DLBT setup policies are dictionary-packed losslessly; unique assets and references are verified without treating a packed request as a new input ID. The small notebooks retrieve the existing 181.02 MiB review ZIP from its recorded Drive location, compute outputs locally, and save only new derived artifacts. The original evidence is never overwritten. No campaign, agent training or model inference is invoked.")
    r.save()


def create_sup2(d,out,figures):
    r=Report("Supplementary 2: CartPole–MuZero results","Cartpole_Muzero_Supplementary_2_Contribution",out)
    r.paragraph("This supplement contains CartPole equivalents of the supplied Supplementary 2 tables. CP-R labels are insertion labels, not changes to the other configurations' numbering. All 18 frameworks remain visible. Unavailable, inapplicable, inconclusive and zero outcomes have different meanings. The combined seven-configuration comparison is deferred.")
    r.heading("S1 — Coverage and analysis cohorts")
    cov=d["native_job_coverage"]
    r.table("CP-R1","Export and execution coverage for all 18 frameworks.",["Framework","Tester stores","Charged executions","Terminal tester states","Native report"],[
        [display_fw(x.framework),f"{int(x.exported_tester_jobs)}/{int(x.planned_tester_jobs)}",integer(x.charged_physical_executions),
         "; ".join(f"{integer(x[k])} {label}" for k,label in [("complete","complete"),("complete_declared_search_budget","budget complete"),("exhausted_native_pool","pool exhausted"),("inconclusive","inconclusive"),("blocked_missing_artifact","blocked")] if x[k]>0) or "Separate native pipeline",
         str(x.native_report_status) if not missing(x.native_report_status) else "—"] for _,x in cov.iterrows()],
        "The 754 stores comprise 740 tester jobs, 12 validation-pair stores and two control stores. There are 297,331 retained rows, including 297,051 tester executions. Five learning/dataset reports use separate units; a zero tester-store count is not zero native work. All stores are present; terminal states do not certify valid native outcomes.",[.15,.13,.16,.31,.25],"native_job_coverage.csv; store_integrity.csv; analysis_audit.json; fault_audit.json")
    r.paragraph("The common clean cohort has four frameworks, two controller profiles and ten repetitions of 500 eligible episodes: 40,000 episodes in total. All 80 runs meet the full 500-episode criterion, so a second clean full-budget table would repeat the same cohort. Indago is blocked. STARLA, AdaStop, DLBT, NR-RL, SBF, π-Fuzz, FS and MDPMorph retain their native testing roles; the five remaining frameworks use separate native learning or dataset procedures.")
    r.heading("S2 / RQ1 — Failure exposure and native outcomes")
    r.table("CP-R2","Mean task failure rates in clean runs.",["Profile","Framework","Mean FR (%)","95% CI (%)","Runs / episodes"],fr_table(d),
            "Equal-weight mean over ten tester repetitions. Each run has 500 eligible episodes. CI: 10,000 tester-run bootstrap resamples conditional on the fixed checkpoint. No native-role result is pooled into this table.",[.13,.22,.17,.28,.20],"common_failure_rates.csv; job_metrics.csv")
    roles=d["separate_role_outcomes"]
    roles=roles[(roles.condition=="clean") & ~roles.framework.isin(FW_ORDER)]
    roles=roles.groupby(["framework","controller","role","row_native_unit"],dropna=False)[["records","known_physical_outcomes","physical_failures"]].sum().reset_index()
    r.table("CP-R3","Physical outcomes from other clean execution roles.",["Profile","Framework","Recorded role","Failures / known outcomes","Fraction (%)"],[
        [SHORTCTRL[x.controller],display_fw(x.framework),str(x.role).replace("_"," "),f"{integer(x.physical_failures)} / {integer(x.known_physical_outcomes)}",num(x.physical_failures/x.known_physical_outcomes,percent=True) if x.known_physical_outcomes else "—"] for _,x in roles.iterrows()],
        "These are descriptive physical-outcome fractions within the recorded role, not common task FRs. Setup/suffix, attacked, paired, reference and learning-data episodes have different denominators and stopping rules. Neither a physical non-failure nor a native non-alarm certifies correctness.",[.11,.15,.37,.22,.15],"separate_role_outcomes.csv (clean, non-common frameworks)")
    stat=d["statistics_all_pairs"]
    omnibus=stat[(stat.metric=="fr") & (stat.test=="Kruskal-Wallis")]
    r.table("CP-R4","Overall comparison of clean run-level FR distributions.",["Profile","Groups / runs each","H","p","Holm p"],[
        [SHORTCTRL[x.controller],"4 / 10",num(x.statistic,3),probability(x.p_value),probability(x.p_holm)] for _,x in omnibus.iterrows()],
        "Tie-corrected asymptotic Kruskal–Wallis tests. Holm family: two CartPole controller-profile tests for clean FR. Conditional on the fixed checkpoint and exchangeability assumptions; not a comparison of trained-agent populations.",[.20,.25,.18,.18,.19],"statistics_all_pairs.csv (fr, Kruskal-Wallis)")
    for number,controller in zip((5,6),CONTROLLERS):
        sub=stat[(stat.metric=="fr") & (stat.controller==controller) & (stat.test=="Exact independent permutation")]
        r.table(f"CP-R{number}",f"{CTRL[controller]}: all pairwise clean FR comparisons.",["Framework A","Framework B","Diff. (pp)","Cliff's δ","p","Holm p"],[
            [x.framework_a,x.framework_b,num(x.mean_difference_a_minus_b,percent=True),num(x.cliffs_delta_a_minus_b,3),probability(x.p_value),probability(x.p_holm)] for _,x in sub.iterrows()],
            "A minus B; ten tester runs per group. Two-sided exact permutation test of absolute mean difference, 184,756 allocations. Holm correction over all six pairs within this profile. Non-significance does not establish equivalence.",[.21,.21,.15,.15,.14,.14],"statistics_all_pairs.csv (fr, exact permutation)")
    r.heading("Framework-native results",2)
    claims=d["native_claims_all_conditions"]
    def count(fw,scope,col="record_count",unit=None):
        q=claims[(claims.framework==fw)&(claims.scope==scope)]
        if unit is not None:q=q[q.unit==unit]
        return int(q[col].sum())
    native_text={
        "AdaStop":("Final sequential comparison",f"{count('AdaStop','native_unit','positive')} differences; {count('AdaStop','native_unit','negative')} non-rejections across 70 jobs."),
        "F-Oracle":("Trials; program suite",f"{count('F-Oracle','reward_policy_trial','positive')}/10 trial alarms; 0/1 suite alarm. The two levels are not interchangeable."),
        "CUSUM-RL":("One chronological dataset","One inconclusive support/fitting result; no binary stationarity verdict."),
        "DLBT":("Final directional goals",f"{count('DLBT','final_goal','positive')}/280 goals detect a difference; {count('DLBT','final_goal','inconclusive')} inconclusive. All 70 overall jobs are inconclusive."),
        "QD-Testing":("MAP-Elites archive","70 final archive diagnostics; common task FR is reported separately. Occupancy/elites are not distinct defects."),
        "STARLA":("Replayed candidates",f"{count('STARLA','native_unit','positive','actually_replayed_STARLA_candidate'):,} positive, {count('STARLA','native_unit','negative','actually_replayed_STARLA_candidate'):,} negative, {count('STARLA','native_unit','inconclusive','actually_replayed_STARLA_candidate'):,} invalid/unresolved. Another 1,810 invalid mutation-prefix records are separate."),
        "Indago":("Prerequisite status","All 30 planned jobs blocked by missing compatible chronological training history; no native outcome."),
        "AlphaTest":("Adaptation points / blocks","12 measured points; 27/36 block-level adaptation successes; 1/27 eligible regressions; one bounded frontier. Not a generic alarm rate."),
        "NR-RL":("Paired robustness profile",f"{count('NR-RL','native_unit'):,} numeric profile results; no generic binary native alarm is defined."),
        "SBF":("Reference and performance pairs",f"70 DFS-reference records; {count('SBF','native_unit','numeric','reference_policy_performance_pair'):,} numeric performance comparisons. Search/reference results are not correctness proofs."),
        "MDPFuzz":("Corpus/crash diagnostics","70 final corpus measurements; common task FR reported separately. Corpus crashes are not independently identified defects."),
        "pi-Fuzz":("Relaxation case",f"{count('pi-Fuzz','native_unit','positive'):,}/{count('pi-Fuzz','native_unit'):,} recorded relaxation alarms. Witness validation is recorded, not independently replayed here."),
        "GMBT":("Guidance fitting","840 fit diagnostics: 70 initial fits and 770 noninitial fits. Noninitial fits record active corrected guidance; no causal benefit of guidance is established."),
        "CureFuzz":("Seed/probe unit",f"{count('CureFuzz','native_unit'):,} numeric seed-with-robustness-probe records; common FR uses physical episodes, not seed records."),
        "RLMutation":("Operator × environment FOM",f"{count('RLMutation','FOM_population','positive')} killed, {count('RLMutation','FOM_population','negative')} not killed, {count('RLMutation','FOM_population','inconclusive')} inconclusive across 48 units. Source GLM/power rule retained."),
        "FS":("Property verdict",f"0/{count('FS','native_unit','negative','property_case'):,} property alarms; tabular TD-update specification inapplicable. Properties are not whole-policy correctness."),
        "MDPMorph":("Relation verdict",f"0/{count('MDPMorph','native_unit','negative'):,} MR2/MR4/MR5 alarms across 7,500 episode pairs; deterministic agreement is not absence of task failures."),
        "μPRL":("Filtering; suite population",f"4/6 retained configurations; {count('μPRL','suite_configuration_population','positive')}/160 suite-population kills. Forty numeric mutation scores; 50-case subsuites, not full campaigns.")}
    r.table("CP-R7","Native outcomes for all 18 evaluated frameworks.",["Framework","Decision / measurement unit","Recorded outcome"],[
        [display_fw(fw),*native_text[fw]] for fw in FRAMEWORKS],
        "Scope: all evaluated conditions for tester jobs, or the separately defined native learning protocol. These units must not be added across frameworks. A positive native decision is not automatically a correct detection of an injected fault. Intermediate looks are excluded from final decision counts.",[.14,.26,.60],"native_claims_all_conditions.csv; native_jobs.csv; native_learning_reports.csv; native_diagnostics.json")
    goals=d["native_dlbt_final_goals"]
    # Use the normalized claim ledger for a condition-level final-goal summary.
    by=d["native_claims_by_condition"]
    q=by[(by.framework=="DLBT") & (by.scope=="final_goal")]
    cols=["record_count","positive","inconclusive"]
    q=q.groupby(["controller","condition"])[cols].sum().reset_index()
    r.table("CP-R8","DLBT final goal decisions, separated from overall job status.",["Profile","Condition","Final goals","Detected difference","Inconclusive"],[
        [SHORTCTRL[x.controller],COND[x.condition],integer(x.record_count),integer(x.positive),integer(x.inconclusive)] for _,x in q.iterrows()],
        "Four directional goals per job. The positive goals are the left-angle goal in all ten value-sign jobs and the left-cart goal in dynamics-swap repetition 10. Unreached targets and exhausted non-rejecting goals remain inconclusive, not negative decisions.",[.15,.30,.18,.19,.18],"native_dlbt_final_goals.csv; native_claims_by_condition.csv")
    fp=d["native_operational_false_alarms"]
    r.table("CP-R9","Operational false alarms on source-verified same-controller nulls.",["Profile","Framework / claim","Condition","False alarms / resolved nulls","Fraction (%)"],[
        [SHORTCTRL[x.controller],"AdaStop return-distribution difference",COND[x.condition],f"{integer(x.false_alarms)} / {integer(x.resolved_structural_negative_decisions)}",num(x.false_alarm_fraction,percent=True)] for _,x in fp.iterrows()],
        "These are structural equal-controller/checkpoint null controls, not an independent empirical certification of a fault-free program. For other native claims, an independently verified claim-matched negative reference is not available; their false-alarm rates are unavailable, not zero.",[.15,.30,.15,.24,.16],"native_operational_false_alarms.csv; native_reference_coverage_all18.csv")
    r.heading("S3 / RQ2 — Failure-discovery efficiency")
    eff=d["efficiency"].query("condition=='clean'")
    rows=[]
    for controller in CONTROLLERS:
        for fw in FW_ORDER:
            x=eff[(eff.controller==controller)&(eff.framework==fw)].iloc[0]
            rows.append([SHORTCTRL[controller],fw,f"{integer(x.detected_runs)}/{integer(x.runs)}",f"{num(x.median_ttf_tests_detected_only,1)} [{integer(x.min_ttf_tests_detected_only)}, {integer(x.max_ttf_tests_detected_only)}]",
                         f"{num(x.mean_prefix300_fr,percent=True)} ({integer(x.runs_prefix300_fr)}/10)",f"{num(x.mean_prefix500_fr,percent=True)} ({integer(x.runs_prefix500_fr)}/10)"])
    r.table("CP-R10","First task failure and failure rates at charged budgets.",["Profile","Framework","Runs with failure","TTF-tests median [min, max]","FR at 300 (%)","FR at 500 (%)"],rows,
        "The test axis counts charged physical executions, including probes where charged. No clean run is censored. Prefixes are views of the actual run, not newly configured short runs. Full 500-episode rates equal the RQ1 cohort.",[.11,.19,.14,.22,.17,.17],"efficiency.csv; job_metrics.csv")
    r.table("CP-R11","Recorded execution time to the first failure.",["Profile","Framework","Timed runs","Median [Q1, Q3] (s)"],[
        [SHORTCTRL[x.controller],x.framework,integer(x.time_runs),interval(x.median_ttf_recorded_execution_seconds,x.q25_ttf_recorded_execution_seconds,x.q75_ttf_recorded_execution_seconds)] for _,x in eff.iterrows()],
        "Clock: cumulative recorded execution_wall_seconds up to the first eligible task failure. This excludes shared preparation, generation/fitting, persistence and missing recovery work. It is not complete elapsed TTF. The retained per-execution clocks are complete for these clean runs even where job-active timing has a gap.",[.16,.25,.17,.42],"efficiency.csv; job_metrics.csv")
    r.figure(figures[1])
    r.heading("S4 / RQ3 — Input for later combined reporting")
    r.paragraph("The profile-specific FR, first-failure and cost summaries are supplied in machine-readable form for the combined analysis. Do not pool MCTS and policy-head results or attribute differences across agent–task configurations solely to the MBRL algorithm. The seven-configuration range table and combined Results and Discussion are not regenerated here.")
    r.heading("S5 / RQ4 — Recorded computational cost")
    cost=d["tester_costs"].query("condition=='clean'")
    r.table("CP-R12","Recorded clean tester time by procedure and controller.",["Profile","Framework","Recorded jobs","Active time median [Q1, Q3] (s)","Gap-flagged jobs"],[
        [SHORTCTRL[x.controller],display_fw(x.framework),f"{integer(x.timed_jobs)}/{integer(x.jobs)}",interval(x.median_active_seconds_lower_bound,x.q25_active_seconds_lower_bound,x.q75_active_seconds_lower_bound,digits=1),integer(x.runs_with_timing_gaps)] for _,x in cost.iterrows()],
        "Times sum unique recorded job-active segments. They include partial observed segments and are lower bounds, not full campaign elapsed wall time. QD-Testing and GMBT MCTS repetition 3 have recorded gaps. Indago values measure the blocked prerequisite check, not a completed test run. Separately recorded native training/evaluation is not silently added.",[.11,.16,.16,.42,.15],"tester_costs.csv; job_metrics.csv")
    r.table("CP-R13","Cost availability for separate native pipelines.",["Framework","Complete procedure time","Reporting boundary"],[
        [fw,"Unavailable", "Recorded asset/phase lower bounds supplied separately; shared assets are not summed once per consumer."] for fw in ["F-Oracle","CUSUM-RL","AlphaTest","RLMutation","μPRL"]],
        "The exporter did not scan native-evaluation caches. A native report or completed training asset does not establish complete preparation, learning, evaluation and analysis time. Missing time is not zero. See native cost CSVs, when recorded, for measured segments and provenance.",[.20,.24,.56],"PREPARATION_SUMMARY.json; native_audit.json; native cost tables")
    r.figure(figures[2])
    r.heading("S6 / RQ5 — Stability across tester repetitions")
    stab=d["stability"].query("condition=='clean'")
    r.table("CP-R14","Variation in clean task failure rates.",["Profile","Framework","FR SD (pp)","Minimum FR (%)","Maximum FR (%)"],[
        [SHORTCTRL[x.controller],x.framework,num(x.sd_fr,percent=True),num(x.min_fr,percent=True),num(x.max_fr,percent=True)] for _,x in stab.iterrows()],
        "Sample SD across ten tester repetitions, using n−1. These repetitions reuse the same checkpoint and do not measure variation across independent training runs.",[.15,.24,.20,.20,.21],"stability.csv")
    r.heading("S7 / RQ6 — Observable failure types and diagnostics")
    div=d["failure_diversity"].query("condition=='clean'")
    r.table("CP-R15","Physical failure labels in clean eligible episodes.",["Profile","Framework","Failure type","Count","Mean rate (%)","95% CI (%)"],[
        [SHORTCTRL[x.controller],x.framework,LABEL[x.failure_type],integer(x.observed_executions),num(x.run_mean_rate,percent=True), "—" if missing(x.rate_ci_low) else f"[{num(x.rate_ci_low,percent=True)}, {num(x.rate_ci_high,percent=True)}]"] for _,x in div.iterrows()],
        "Each row uses 5,000 eligible episodes in ten runs; the rate is the mean of run-level label rates. Denominator: all eligible episodes, not only failing episodes. Labels can overlap. A dash marks a constant observed sample for which resampling does not estimate wider uncertainty. Counts concern observable types, not distinct defects.",[.11,.18,.25,.12,.15,.19],"failure_diversity.csv; run_failure_labels.csv")
    diag=d["diagnostics"].query("condition=='clean'")
    diag=diag.groupby(["framework","controller","diagnostic"])[["count","records"]].sum().reset_index()
    pivot=diag.pivot(index=["framework","controller"],columns="diagnostic",values="count").reset_index()
    diag_records=diag.pivot(index=["framework","controller"],columns="diagnostic",values="records")
    def diagnostic_count(row, diagnostic):
        if diag_records.loc[(row.framework,row.controller),diagnostic] == 0:
            return "—"
        return integer(row[diagnostic])
    r.table("CP-R16","Additional diagnostics and execution issues in clean tester records.",["Profile","Framework","Return <350","Setup terminated","Invalid action","Process error"],[
        [SHORTCTRL[x.controller],display_fw(x.framework),*[diagnostic_count(x,k) for k in ("low_return350_diagnostic","setup_terminated","invalid_action","process_error")]] for _,x in pivot.iterrows()],
        "Counts use the framework's recorded execution roles, not a common denominator. A dash means no executed records were available (Indago was blocked), not an observed zero. Return below 350 is not the task-failure oracle. Setup termination, invalid action and process error are recorded diagnostics/issues, not additional inferred underlying defects. Denominators are retained in diagnostics.csv.",[.12,.22,.17,.19,.15,.15],"diagnostics.csv (clean)")
    r.figure(figures[3])
    r.heading("S8 / RQ7 — Component effects and injected conditions")
    panel=d["fault_validation_summary"]
    for number,controller in zip((17,18),CONTROLLERS):
        q=panel[(panel.controller==controller)&(panel.condition!="clean")].set_index("condition").loc[CONDITIONS[1:]]
        r.table(f"CP-R{number}",f"{CTRL[controller]}: fixed-input validation effects.",["Condition","Target used","Local change","Action change","New failure","Both fail","Clean fail → pass"],[
            [COND[k],"—" if missing(x.component_used) else integer(x.component_used),integer(x.internal_changed),integer(x.action_changed_recorded),integer(x.new_failure),integer(x.existing_failure),integer(x.resolved_failure)] for k,x in q.iterrows()],
            "Each row has 20 retained matched pairs. Clean failures: "+str(int(panel[(panel.controller==controller)&(panel.condition=="clean")].iloc[0].clean_failure))+"/20. *Value sign is a generic diagnostic, not classified as MBRL-specific. Target/local/action fields are retained instrumentation/comparison outputs; physical outcome transitions are recomputed from both exported arms. These panel results are not framework detections.",[.25,.12,.12,.13,.12,.12,.14],"fault_validation_pairs.csv; fault_validation_summary.csv")
    r.figure(figures[4])
    fr=d["fault_fr_by_condition"]
    rows=[]
    for fw in FW_ORDER:
        q=fr[(fr.framework==fw)&(fr.controller=="declared_mcts25")].set_index("condition")
        rows.append([fw,*[num(q.loc[c,"mean_fr_pct"]) for c in CONDITIONS]])
    r.table("CP-R19","MCTS mean task FR (%) by evaluated condition.",["Framework","Clean","Sham","Dynamics","Reward","Value*","Zero discount"],rows,
        "Ten repetitions per cell. There are 500 eligible episodes per repetition except CureFuzz/value sign, which has 80 (800 total) and an inconclusive native search status because it found no noncrashing seed corpus. Its 100% is a resolved physical-outcome rate over those 80 episodes, not a complete 500-execution result; 300/500 prefixes are unavailable. Conditions have different tester seeds and selected inputs. Differences between these cells are not fixed-input causal fault effects. *Generic value-head diagnostic.",[.24,.12,.12,.13,.13,.12,.14],"fault_fr_by_condition.csv; fault_fr_per_run.csv; fault_fr_prefix_per_run.csv")
    overlap=d["fault_input_overlap_summary"]
    r.table("CP-R20","Exact distinct-input overlap: clean versus each compared condition.",["Framework","Compared condition","Prefix per arm","Jaccard mean (%)","Identical sets / runs","Mean inputs only in clean","Mean inputs only in compared"],[
        [x.framework,COND[x.condition],integer(x.prefix_min) if x.prefix_min==x.prefix_max else f"{integer(x.prefix_min)}–{integer(x.prefix_max)}",num(x.input_overlap_pct_mean),f"{integer(x.identical_sets_repetitions)} / {integer(x.runs)}",num(x.mean_only_clean_input_count,1),num(x.mean_only_other_input_count,1)] for _,x in overlap.iterrows()],
        "MCTS only. Runs are aligned by repetition label, not matched RNG: the condition contributes to the tester seed. Exact input_id excludes seed; sets are compared at equal eligible prefixes. Only-in columns are counts of distinct inputs, not FR. Every observed Jaccard range is [0,0]%. Zero overlap, also observed for sham, does not establish fault-driven selection.",[.16,.20,.12,.13,.13,.13,.13],"fault_input_overlap_summary.csv; fault_input_overlap_per_run.csv; campaign.py:_build_plan")
    r.table("CP-R21","Availability of framework-generated matched-failure estimates.",["Framework","Conditions compared","Direct exact matches","Matched new-failure FR","Reason"],[
        [fw,"Sham and four perturbations","0 in each comparison","Unavailable","Different selected inputs/seeds; saved counterfactual labels lack the separately referenced clean-control artifacts in this ZIP."] for fw in FW_ORDER],
        "There are 200 repetition-label comparisons overall (4 frameworks × 5 conditions × 10). Zero directly matched pairs is a coverage count. It is not a zero induced-failure rate. The independent fixed-input panel is reported separately. Annotation-only values are quarantined in the machine-readable audit, not promoted to certified detections.",[.17,.21,.15,.18,.29],"fault_observed_matches_summary.csv; fault_counterfactual_annotations_summary.csv; fault_audit.json")
    r.heading("Native mutation and adaptation details",2)
    fom=d["native_rlmutation_fom"]
    summary=[]
    for op,g in fom.groupby("operator",sort=False):
        summary.append([op,len(g),int(g.native_killed.eq(True).sum()),int(g.native_killed.eq(False).sum()),int(g.native_killed.isna().sum())])
    r.table("CP-R22","RLMutation first-order decisions by operator.",["Operator","Environment units","Killed","Not killed","Inconclusive"],summary,
        "Eight evaluated environment points and ten bounded-continuation blocks per operator/environment decision. Preserve the evaluated source GLM/effect/power rule. The CSV retains literal-source and corrected-power diagnostics, source ratio decisions and paired sign-flip sensitivity; these must not silently replace one another.",[.20,.22,.18,.20,.20],"native_rlmutation_fom.csv")
    filt=d["native_muprl_filter"]
    r.table("CP-R23","μPRL configuration filtering.",["Configuration","Eligible pairs / blocks","Source killing rate","Retained","Exclusion reason"],[
        [str(x.operator),f"{integer(x.eligible_pairs)}/{integer(x.pairs)}",num(x.source_killing_rate),str(bool(x.eligible_after_filtering)),"—" if missing(x.exclusion_reason) else str(x.exclusion_reason)] for _,x in filt.iterrows()],
        "Six evaluated configurations. A retained configuration is a filter outcome, not a newly discovered defect. The likely_equivalent label is a filter label, not proof of equivalence. Matched continuation blocks share a pretrained base subject. Source Fisher decisions and paired McNemar sensitivity are stored separately.",[.31,.18,.17,.12,.22],"native_muprl_filter.csv; native_muprl_pair_sensitivity.csv")
    scores=d["native_muprl_mutation_scores"].copy();scores["framework"]=scores.suite.str.split("/").str[0]
    r.table("CP-R24","μPRL mutation scores of the generated 50-case subsuites.",["Framework","Subsuites","Mean score","Minimum","Maximum"],[
        [fw,integer(len(g)),num(g.mutation_score.mean(),4),num(g.mutation_score.min(),4),num(g.mutation_score.max(),4)] for fw,g in scores.groupby("framework")],
        "The score averages killing rates within retained operator families, then across families; it is not simply the fraction of configurations killed. These scores concern 50-case subsuites, not the full 500-execution campaigns. Shared originals and evaluation assets do not create additional independent training populations. Full per-suite and per-configuration results are supplied as CSV.",[.25,.16,.21,.19,.19],"native_muprl_mutation_scores.csv; native_muprl_suite_populations.csv")
    if "native_training_cost_by_consumer_set" in d:
        asset_costs=d["native_training_cost_by_consumer_set"]
        r.table("CP-R25","Separately recorded native asset-invocation costs.",["Consumer set","Unique assets","Prefix-derived assets","Invocation segments","Observed seconds (lower bound)"],[
            [x.consumer_set,integer(x.unique_assets),integer(x.prefix_derived_assets),integer(x.invocation_segments),num(x.summed_asset_invocation_wall_seconds_lower_bound,1)] for _,x in asset_costs.iterrows()],
            "Disjoint consumer sets avoid counting shared originals once per framework. This is observed invocation wall time, including recorded reload/reuse calls, not complete learning/evaluation cost or elapsed campaign duration. Twenty μPRL prefix derivations do not add their inherited original training timers again. One RLMutation asset has a timing gap. Native evaluation-cache cost is absent.",[.26,.15,.18,.18,.23],"native_training_cost_by_consumer_set.csv; native_training_cost_segments.csv; native_asset_training_costs.csv")
    r.table("CP-R26","RLMutation decisions for every evaluated operator–environment unit.",["Environment (cart, pole mass)","Operator","Native verdict","p","Effect d","Source power"],[
        [x.environment,x.operator,"Inconclusive" if missing(x.native_killed) else "Killed" if x.native_killed else "Not killed",probability(x.p_value),num(x.cohen_d,3),num(x.power_artifact,3)] for _,x in fom.iterrows()],
        "These are the evaluated source-rule decisions, not a corrected redefinition. A displayed p-value of 0.00e+00 is numerical underflow in the stored calculation, not an exact mathematical zero. The source power calculation supplies Cohen's d where its ANOVA calculation expects f. The corrected f=d/2 diagnostic, source ratio result and matched-block sensitivity are supplied separately in the CSV. No decision is promoted from inconclusive to not killed. Each decision uses ten continuation blocks conditional on the saved base subject.",[.28,.12,.19,.13,.14,.14],"native_rlmutation_fom.csv")
    points=d["native_alphatest_points"]
    r.table("CP-R27","AlphaTest evaluated adaptation points.",["Point","Environment (cart, pole mass)","Adaptation probability","Regression probability","Origin"],[
        [integer(x.point_index),x.parameters,num(x.adaptation_probability,3),num(x.regression_probability,3),str(x.origin).replace("_"," ")] for _,x in points.iterrows()],
        "The saved baseline point is not a newly executed adaptation point. Twelve measured points use three continuation blocks each. Regression is conditioned on adaptation success; values with no eligible success denominator remain unavailable. These probabilities are procedure outputs, not generic fault alarms or a universal plasticity claim.",[.08,.26,.19,.19,.28],"native_alphatest_points.csv; native_alphatest_blocks.csv")
    r.heading("S9 — Supported sensitivity and reporting limits")
    r.paragraph("Supported sensitivities include the predeclared 300-execution common prefix, an explicitly descriptive 80-execution condition prefix to include the shortened CureFuzz/value-sign runs, per-run physical-label rates, the saved RLMutation paired sensitivity, and μPRL source-rule versus paired sensitivity. They do not introduce new experiments. The 80-prefix is not a new primary budget. APFD/APFDc are unavailable because an independently validated ordered test-by-fault detection matrix is not supplied.")
    r.paragraph("Independently verified native fault-detection accuracy is unavailable for claims lacking claim-matched reference truth. Clean and sham are not automatically negative references for every native claim. Retained π-Fuzz witnesses and generated-case counterfactual labels are not independently replayed here. The current audit also does not reopen omitted checkpoints, reconstruct every raw trajectory, or certify exact upstream-paper fidelity. These gaps remain separate from observed zeros and inconclusive native outcomes.")
    r.save()


def build(data,native,fault,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=load(data,native,fault)
    d["curves"]=pd.read_csv(Path(data)/"discovery_curves.csv.gz")
    figures=build_figures(d,out/"figures")
    create_paper(d,out,figures)
    create_sup1(d,out)
    create_sup2(d,out,figures)
    write_json(out/"report_build_manifest.json",{"reporting_id":"Cartpole_Muzero","campaign_id":CAMPAIGN_ID,
        "input_review_sha256":EXPECTED_ARCHIVE_SHA256,"source_archive_on_drive":DRIVE_ARCHIVE,
        "figures":[x["id"] for x in figures],"tables":sorted(p.stem for p in (out/"tables").glob("*.csv")),
        "main_manuscript_numbering_verified":False,"shared_root_notebook_interface_verified":False,
        "other_configuration_numbers_imported":False,"new_experiments_executed":False,
        "note":"Soft-teal publication rendering; the supplied supplements contain table schemas but no figure style source. Exact earlier plotting-code equivalence is not claimed."})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True);p.add_argument("--native",required=True);p.add_argument("--fault",required=True);p.add_argument("--output",required=True)
    a=p.parse_args(); print(build(a.data,a.native,a.fault,a.output))
