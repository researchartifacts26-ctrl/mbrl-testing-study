"""Publication views of audited Connect Four tables, not an analysis engine.

Inputs are the typed outputs of make_tables/build_figures. No empirical values
are embedded here. The source tables, full-precision CSVs and original evidence
are never edited. ReportLab PDFs and LaTeX table previews are distinct outputs.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

from matplotlib import font_manager
from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

VERSION = "connect4_seven_rq_renderer_v3.1.0_saved_observations"
PAGE_W, PAGE_H = A4
MARGIN = 37
WIDTH = PAGE_W - 2 * MARGIN
TEAL = colors.HexColor("#286A7D")
DARK = colors.HexColor("#233C43")
MUTED = colors.HexColor("#566C73")
RULE = colors.HexColor("#B9CDD0")
PALE = colors.HexColor("#F2F7F6")
WARM = colors.HexColor("#FCF6E8")


def normalize(text):
    return str(text).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ").replace("\u2212", "-")


def human(text):
    return normalize(text).replace("_", " ")


def number(value, decimals=3):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value == int(value):
            return f"{int(value):,}"
        if 0 < abs(value) < 0.001:
            return f"{value:.3g}"
        return f"{value:.{decimals}f}"
    return normalize(value)


def compact(value, *, depth=0, collection_limit=14):
    """Readable value, with explicit collection summaries rather than data dumps."""
    if isinstance(value, dict):
        if depth >= 3:
            return f"{len(value)} named fields; full values in the table CSV / protocol JSON"
        return "\n".join(f"{human(k)}: {compact(v, depth=depth+1, collection_limit=collection_limit)}"
                         for k, v in value.items()) or "None recorded"
    if isinstance(value, (list, tuple)):
        if not value:
            return "None recorded"
        if len(value) > collection_limit or (depth >= 2 and any(isinstance(x,(dict,list,tuple)) for x in value)):
            return f"{len(value)} recorded entries; full values in the table CSV / protocol JSON"
        return "; ".join(compact(x, depth=depth+1, collection_limit=collection_limit) for x in value)
    return number(value)


def esc(text):
    return html.escape(normalize(text), quote=False).replace("\n", "<br/>")


def register_fonts():
    fonts = {
        "C4Sans": font_manager.FontProperties(family="DejaVu Sans", weight="normal"),
        "C4SansBold": font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        "C4SansItalic": font_manager.FontProperties(family="DejaVu Sans", style="oblique"),
        "C4Mono": font_manager.FontProperties(family="DejaVu Sans Mono"),
    }
    paths={}
    for name, prop in fonts.items():
        path=font_manager.findfont(prop, fallback_to_default=False)
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name,path))
        paths[name]=str(path)
    pdfmetrics.registerFontFamily("C4Sans", normal="C4Sans", bold="C4SansBold", italic="C4SansItalic", boldItalic="C4SansBold")
    return paths


def styles():
    common=dict(fontName="C4Sans",textColor=DARK,splitLongWords=True,allowWidows=0,allowOrphans=0)
    return {
        "title":ParagraphStyle("C4Title",fontSize=23,leading=28,spaceAfter=12,**common),
        "subtitle":ParagraphStyle("C4Subtitle",fontSize=12,leading=16,textColor=TEAL,fontName="C4Sans",spaceAfter=16),
        "h1":ParagraphStyle("C4H1",fontName="C4SansBold",fontSize=14,leading=18,textColor=TEAL,spaceBefore=14,spaceAfter=9,keepWithNext=True),
        "h2":ParagraphStyle("C4H2",fontName="C4SansBold",fontSize=11.2,leading=15,textColor=TEAL,spaceBefore=12,spaceAfter=7,keepWithNext=True),
        "h3":ParagraphStyle("C4H3",fontName="C4SansBold",fontSize=9.8,leading=13,textColor=DARK,spaceBefore=9,spaceAfter=5,keepWithNext=True),
        "body":ParagraphStyle("C4Body",fontSize=9.5,leading=13.3,spaceAfter=8,**common),
        "small":ParagraphStyle("C4Small",fontSize=8.2,leading=11.2,spaceAfter=6,**common),
        "note":ParagraphStyle("C4Note",fontName="C4Sans",fontSize=8.3,leading=11.3,textColor=MUTED,spaceAfter=8,splitLongWords=True),
        "cell":ParagraphStyle("C4Cell",fontSize=8.25,leading=11.2,spaceAfter=0,**common),
        "cell_small":ParagraphStyle("C4CellSmall",fontSize=8,leading=10.6,spaceAfter=0,**common),
        "header":ParagraphStyle("C4Header",fontName="C4SansBold",fontSize=8.2,leading=11.2,textColor=colors.white,spaceAfter=0,splitLongWords=True),
        "source":ParagraphStyle("C4Source",fontSize=8.1,leading=11.2,spaceAfter=7,**common),
    }


class C4Document(BaseDocTemplate):
    def __init__(self,path,short_title,**kwargs):
        super().__init__(str(path),pagesize=A4,leftMargin=MARGIN,rightMargin=MARGIN,
                         topMargin=47,bottomMargin=44,allowSplitting=1,
                         title=short_title,author="Connect Four reporting contribution",**kwargs)
        self.short_title=short_title;self.section_pages={}
        frame=Frame(MARGIN,44,WIDTH,PAGE_H-91,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates(PageTemplate(id="standard",frames=[frame],onPage=self.page_decoration))

    def page_decoration(self,canvas,doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE);canvas.setLineWidth(.45)
        canvas.line(MARGIN,PAGE_H-30,PAGE_W-MARGIN,PAGE_H-30)
        canvas.setFont("C4Sans",7.7);canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN,PAGE_H-23,"MuZero - Connect Four")
        canvas.drawRightString(PAGE_W-MARGIN,PAGE_H-23,self.short_title)
        canvas.line(MARGIN,31,PAGE_W-MARGIN,31)
        canvas.drawString(MARGIN,19,"Configuration contribution; not the combined seven-subject manuscript")
        canvas.drawRightString(PAGE_W-MARGIN,19,f"{doc.page}")
        canvas.restoreState()

    def afterFlowable(self,flowable):
        if hasattr(flowable,"c4_anchor"):
            key,title=flowable.c4_anchor
            self.section_pages.setdefault(key,self.page)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title,key,level=0,closed=False)


def paragraph(text,sty):
    return Paragraph(esc(text),sty)


def heading(text,sty,anchor=None):
    p=paragraph(text,sty)
    if anchor:p.c4_anchor=(anchor,normalize(text))
    return p


WIDTHS={
 "T1":[.21,.47,.32],"T2":[.24,.76],"T3":[.16,.12,.38,.34],
 "T4":[.28,.12,.18,.22,.20],"T5":[.17,.43,.40],
 "S2":[.17,.10,.12,.12,.24,.25],"S3":[.16,.20,.07,.23,.18,.16],
 "S4":[.16,.19,.08,.14,.14,.14,.15],"S5":[.16,.10,.12,.12,.13,.37],
 "S6":[.14,.17,.25,.14,.16,.14],"S7":[.15,.32,.13,.40],
 "S8":[.09,.28,.63],"S9":[.20,.11,.14,.10,.13,.32],"S10":[.38,.62],
 "S11":[.23,.20,.12,.12,.12,.21],"S12":[.17,.21,.16,.46],
 "S13":[.19,.08,.09,.11,.16,.23,.14],"S14":[.23,.44,.21,.12],
 "S15":[.16,.20,.10,.16,.38],"S16":[.17,.21,.11,.14,.14,.23],
 "S17":[.15,.20,.26,.12,.15,.12],"S18":[.18,.12,.13,.15,.10,.32],
 "S19":[.24,.20,.56],"S20":[.21,.46,.33],"S21":[.15,.19,.11,.55],
 "S22":[.68,.12,.20],"S23":[.16,.22,.62],
 "native_S3":[.13,.23,.22,.13,.13,.16],
 "rq_map":[.10,.31,.59],"placement":[.24,.76],
 "native_amendment":[.13,.22,.25,.40],"starla_summary":[.26,.11,.19,.19,.25],
 "starla_clocks":[.26,.10,.22,.16,.26],
 "analysis_closure":[.28,.18,.54],"availability":[.34,.12,.14,.12,.14,.14],
 "native_overview":[.13,.19,.30,.38],"oracle_summary":[.16,.25,.19,.20,.20],
}


def width_fractions(tid,columns):
    values=WIDTHS.get(tid)
    if values and len(values)==len(columns):return values
    if len(columns)==2:return [.23,.77]
    return [1/len(columns)]*len(columns)


def chunks(text,max_chars=1300):
    """Break unusually large content into explicit continuation rows."""
    words=str(text).split(" ");result=[];current=""
    for word in words:
        if current and len(current)+len(word)+1>max_chars:
            result.append(current);current=word
        else:current+=(" " if current else "")+word
    if current or not result:result.append(current)
    return result


def render_grid(columns,rows,tid,st):
    widths=[WIDTH*x for x in width_fractions(tid,columns)]
    data=[[paragraph(c["label"],st["header"]) for c in columns]]
    for row in rows:
        values=[compact(row.get(c["key"])) for c in columns]
        # This limit only paginates long cell text; no text is discarded.
        pieces=[chunks(v,max(250,int(w*5))) for v,w in zip(values,widths)]
        count=max(map(len,pieces),default=1)
        for part in range(count):
            data.append([paragraph(p[part] if part<len(p) else ("(continued)" if part and i==0 else ""),st["cell"])
                         for i,p in enumerate(pieces)])
    if len(data)==1:
        data.append([paragraph("No display-eligible rows; see the stated status and full CSV." if i==0 else "",st["cell"]) for i in range(len(columns))])
    table=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT",splitByRow=1)
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),TEAL),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,0),6),("BOTTOMPADDING",(0,0),(-1,0),6),
        ("TOPPADDING",(0,1),(-1,-1),5),("BOTTOMPADDING",(0,1),(-1,-1),5),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,PALE]),
        ("LINEBELOW",(0,0),(-1,0),.5,TEAL),("LINEBELOW",(0,-1),(-1,-1),.4,RULE),
    ]))
    return table


def table_footer(t,st):
    details=", ".join(str(x) for x in t.get("details",[]))
    lines=[paragraph(t.get("notes",""),st["note"])]
    lines.append(paragraph(f"Full table: tables/{t.get('csv',t['id']+'.csv')}. "
                           f"Working ID {t['id']}; unified-contract counterpart: {t.get('unified_contract_mapping','not specified')}.",st["small"]))
    if details:lines.append(paragraph("Supporting records: "+details,st["small"]))
    if t.get('original_details'):
        lines.append(paragraph("Historical detailed-audit locations are retained in the table metadata and original saved export. They are not all copied into this outputs-only reporting package.",st['small']))
    return lines


def source_ledger(protocol_dir,data):
    p=Path(protocol_dir)/"primary_source_ledger.json"
    ledger=json.loads(p.read_text()) if p.is_file() else {}
    sources=ledger.get("sources",[]) if isinstance(ledger,dict) else ledger
    if not sources:
        sources=[x.get("literature",{}) for x in data.get("fidelity",[]) if x.get("literature")]
    result=[];seen=set()
    for r in sources:
        key=(r.get("framework"),r.get("url"))
        if key in seen:continue
        seen.add(key);result.append({**r,"reference_id":f"P{len(result)+1:02d}"})
    return result,ledger.get("warning","") if isinstance(ledger,dict) else ""


def source_links(framework,sources):
    rows=[r for r in sources if r.get("framework")==framework]
    return " ".join(f'<link href="{html.escape(r.get("url",""),quote=True)}" color="#286A7D">[{r["reference_id"]}]</link>' for r in rows if r.get("url"))


def short_settings(settings):
    s=settings if isinstance(settings,dict) else {}
    cfg=s.get("effective_constructor_config_reconstructed_from_saved_config",{})
    overrides=s.get("observed_method_overrides",{})
    # Structured F-Oracle reward presets are shared input artifacts, not useful
    # repeated prose. Preserve their identities and scalar settings once below.
    reward_sets=[]
    for scope,values in (("Saved constructor configuration",cfg),("Method-specific overrides",overrides)):
        presets=values.get("reward_policies")
        if isinstance(presets,list) and all(isinstance(p,dict) for p in presets):
            existing=next((row for row in reward_sets if row["presets"]==presets),None)
            if existing is not None:existing["scopes"].append(scope)
            else:reward_sets.append({"presets":presets,"scopes":[scope]})
    reward_scopes={scope for collection in reward_sets for scope in collection["scopes"]}
    cfg_short={k:v for k,v in cfg.items() if k not in {"training_template","training_corpus","asset_imports","corpus_lineage"}
               and not ("Saved constructor configuration" in reward_scopes and k=="reward_policies")}
    rows=[]
    if cfg_short:rows.append(("Saved constructor configuration",compact(cfg_short)))
    override_short={k:v for k,v in overrides.items() if not ("Method-specific overrides" in reward_scopes and k=="reward_policies")}
    override_text=compact(override_short) if override_short else ("Reward-policy presets are identified once below." if "Method-specific overrides" in reward_scopes else "None recorded in the supplied configuration.")
    rows.append(("Method-specific overrides",override_text))
    for collection in reward_sets:
        presets=collection["presets"]
        rows.append(("Reward-policy preset collection",f"{len(presets)} structured presets. Sources: {' and '.join(collection['scopes'])}. "
                     +("Both sources contain the same collection." if len(collection['scopes'])>1 else "")))
        rows.append(("Reward-policy IDs","\n".join(str(p.get("reward_policy_id","ID not recorded")) for p in presets)))
        scalar_keys=sorted({k for p in presets for k,v in p.items() if k!="reward_policy_id" and not isinstance(v,(list,dict))})
        scalar_values={}
        for key in scalar_keys:
            values=[p.get(key) for p in presets]
            scalar_values[key]=values[0] if values and all(v==values[0] for v in values) else {
                str(p.get("reward_policy_id",i)):p.get(key) for i,p in enumerate(presets)}
        if scalar_values:rows.append(("Reward-policy scalar settings",compact(scalar_values)))
        rows.append(("Structured preset arrays","Each preset's complete reference-prefix and ideal-action arrays remain in tables/S1.csv and protocol/framework_fidelity.json. They are shared input definitions, not additional observed execution results."))
    unique=[];seen=set()
    for r in s.get("static_default_expressions",[]):
        key=(r.get("setting"),r.get("default_expression"))
        if key in seen:continue
        seen.add(key);unique.append(f"{r.get('setting')}: {r.get('default_expression')}")
    if unique:rows.append(("Source defaults / expressions", "; ".join(unique)))
    omitted=[k for k in ["training_template","training_corpus","asset_imports","corpus_lineage"] if k in cfg]
    if omitted:
        rows.append(("Shared or large artifacts", "; ".join(omitted)+" retained in the exact settings JSON. See S23 for the common design and training contract; no artifact arrays are reproduced here."))
    rows.append(("Interpretation", "Source defaults are documented expressions, not proof each branch was exercised. Saved overrides and constructor configuration take precedence. Full source locators and shared base defaults remain in the machine-readable settings."))
    return rows


def s1_blocks(t,data,sources):
    lookup={f["framework"]:f for f in data.get("fidelity",[])}
    result=[]
    for r in t.get("display_rows",t["rows"]):
        fw=r["framework"];f=lookup.get(fw,{})
        fields=[("Native target",r.get("native_target",f.get("native_target"))),
                ("Access",r.get("access",f.get("access_required"))),
                ("Evaluated mechanism",r.get("procedure",f.get("implemented_procedure"))),
                ("Task interface / adaptation",r.get("adaptation",f.get("adaptations"))),
                ("Native unit",f.get("native_unit")),
                ("Fidelity class",human(r.get("fidelity",f.get("fidelity_class","unverified")))),
                ("Omissions",r.get("omissions",f.get("omissions"))),
                ("Limits",r.get("limitations",f.get("limitations")))]
        fields.extend(short_settings(r.get("settings",f.get("settings",{}))))
        fields.append(("Code evidence",r.get("source_refs",f.get("source_refs",[]))))
        refs=[s for s in sources if s.get("framework")==fw]
        fields.append(("Primary sources", "; ".join(f"[{s['reference_id']}] {s.get('title','')} - {s.get('url','')}" for s in refs) or "No verified primary URL supplied; do not infer full upstream equivalence."))
        result.append((fw,[{"field":label,"value":compact(value)} for label,value in fields if value is not None]))
    return result


def native_panel_rows(t,data):
    if "native_display_rows" in t:return t["native_display_rows"]
    # Development compatibility: exact same clean, non-common role boundaries.
    common_fw={r['framework'] for r in data.get('common',[]) if r.get('n_complete_runs',0)>0}
    return [r for r in data.get("native_roles",[]) if r.get("condition")=="clean" and r.get("framework") not in common_fw]


def native_panel(t,data,st):
    rows=[]
    for r in native_panel_rows(t,data):
        rows.append({**r,"role_endpoint":f"{r.get('role','N/A')} / {r.get('endpoint','N/A')}"})
    if not rows:return []
    note=t.get("native_display_note", "Separate clean-labelled native roles only. These are pooled descriptive physical observations within exact policy/role/endpoint cohorts, not independent repetitions or clean-policy common FR. Derived-native-learning aggregations may include original and mutant contexts. SBF fuzz_reference_replay executes a scripted winning reference sequence, not the MuZero policy, despite the export's primary_subject policy-origin label. All conditions and effective conditions remain in S3_native_roles.csv. Absence of an eligible game-role row is not a zero failure rate.")
    columns=[{"key":k,"label":label} for k,label in [
        ("framework","Framework"),("role_endpoint","Role / endpoint"),("policy_origin","Policy origin"),
        ("verified_executions","Verified executions"),("observable_failures","Observed failures"),("observable_failure_fraction","Fraction")]]
    return [CondPageBreak(180),heading("S3. Separate native-role observations",st["h3"]),
            paragraph(note,st["note"]),render_grid(columns,rows,"native_S3",st)]


def oracle_examples(data,st):
    examples=data.get("oracle_examples",[])
    if isinstance(examples,dict):examples=examples.get("examples",examples.get("rows",[]))
    if not examples:return []
    story=[CondPageBreak(190),heading("S23. Trace-linked input and oracle illustrations",st["h3"]),
           paragraph("Selected saved examples illustrate the recorded input and verdict. They are not a representative statistical sample or new policy executions. Full event identities and saved actions are in audit/illustrative_saved_examples.json.",st["note"])]
    for e in examples:
        event=str(e.get("event_id","not recorded"))
        prefix=e.get("setup_prefix")
        # Small ordered action sequences are the actual illustrated test input;
        # preserve every move rather than applying the generic array summary.
        if isinstance(prefix,(list,tuple)):
            prefix=json.dumps(prefix,ensure_ascii=False)
        values=[("Example",e.get("example",e.get("kind",e.get("label",e.get("selection","Saved trace"))))),
                ("Input prefix",prefix),("Tested player",e.get("tested_player")),
                ("Endpoint / role",str(e.get("endpoint",""))+" / "+str(e.get("role",""))),
                ("Score",e.get("score")),("Verified failure",e.get("verified_failure")),
                ("Observed labels",e.get("labels")),("Event ID",event[:18]+"... (full ID in the example JSON)" if len(event)>18 else event)]
        story.append(render_grid([{"key":"field","label":"Field"},{"key":"value","label":"Saved observation"}],
                                 [{"field":k,"value":v} for k,v in values],"example",st))
        story.append(Spacer(1,8))
    return story


def starla_clock_display(data):
    """Format the already validated per-condition clock summary without inference."""
    recovery=data.get('starla_observation_recovery',{})
    if recovery.get('status')!='verified_saved_observations':
        return None
    summary=data.get('starla_clock_summary',[])
    clocks=data.get('starla_first_failure_clocks',[])
    if len(summary)!=5 or len(clocks)!=recovery['clock_records']:
        raise ValueError('Verified STARLA recovery is missing its clock reporting rows')
    rows=[]
    for row in summary:
        rows.append({'condition':human(row['condition']),
                     'timed':f"{row['timed_events']}/{row['jobs']}",
                     'mean_sd':f"{number(row['mean_ttf_seconds'])} +/- {number(row['sd_ttf_seconds'])}",
                     'median':number(row['median_ttf_seconds']),
                     'range':f"{number(row['min_ttf_seconds'])} - {number(row['max_ttf_seconds'])}"})
    columns=[{'key':key,'label':label} for key,label in [
        ('condition','Condition'),('timed','Timed / jobs'),('mean_sd','Mean +/- SD (s)'),
        ('median','Median (s)'),('range','Range (s)')]]
    hardware={row.get('hardware_id') for row in clocks}
    hardware_note=('All recovered clock records share one recorded hardware ID. '
                   if len(hardware)==1 and None not in hardware else
                   'Recorded hardware identities remain attached to individual clock rows. ')
    note=('Active cumulative marginal testing seconds at the first verified common failure, summarized '
          'descriptively across eligible tester-run clocks; SD is the sample SD. '+hardware_note+
          'These clocks are not calendar elapsed time, concurrent-job makespan or native-alarm times. '
          'They do not establish full-job cost-timer coverage or cross-framework speed comparability. '
          'Observed and marginal clocks were sampled separately; their small numerical difference is '
          'not an excluded-cost estimate. Sources: tables/STARLA_v2_first_failure_clock_summary.csv '
          'and tables/STARLA_v2_first_failure_clocks.csv; audit/starla_saved_observations_verification.json.')
    return columns,rows,note


def table_story(t,data,sources,st):
    story=[CondPageBreak(125),heading(f"{t['id']}. {t['title']}",st["h2"],f"table-{t['id']}")]
    if t['id']=="S1":
        story.extend(table_footer(t,st))
        for fw,rows in s1_blocks(t,data,sources):
            story.extend([CondPageBreak(260),heading(fw,st["h3"]),render_grid(
                [{"key":"field","label":"Aspect"},{"key":"value","label":"Evaluated method and evidence"}],rows,"fidelity",st),Spacer(1,7)])
        return story
    rows=t.get("display_rows",t.get("rows",[]))
    columns=t["columns"]
    story.append(render_grid(columns,rows,t["id"],st))
    story.append(Spacer(1,6));story.extend(table_footer(t,st))
    if t['id']=="S3":story.extend(native_panel(t,data,st))
    if t['id']=="S13":
        clock_display=starla_clock_display(data)
        if clock_display:
            clock_columns,clock_rows,clock_note=clock_display
            story.extend([CondPageBreak(280),heading('S13. Recovered STARLA-v2 discovery clocks',st['h3'],'starla-clock-summary'),
                          render_grid(clock_columns,clock_rows,'starla_clocks',st),Spacer(1,7),paragraph(clock_note,st['note'])])
    if t['id']=="S23":story.extend(oracle_examples(data,st))
    return story


def figure_story(fig,output_dir,st):
    path=Path(output_dir)/"figures"/(fig['stem']+".png")
    if not path.is_file():raise FileNotFoundError(f"Missing figure asset: {path}")
    with PILImage.open(path) as im:w,h=im.size
    width=min(WIDTH,float(fig.get("width_inches",7.16))*72)
    height=width*h/w
    if height>PAGE_H-225:
        factor=(PAGE_H-225)/height;width*=factor;height*=factor
    title=fig.get("id",fig['stem'].split('_')[0])
    return [PageBreak(),heading(f"{title}. {human(fig['stem'].split('_',1)[1])}",st["h2"],"figure-"+title),
            Image(str(path),width=width,height=height),Spacer(1,8),
            paragraph(fig['caption'],st['note']),
            paragraph(f"Full-precision data: figures/{fig['stem']}.csv. Standalone PDF/SVG are vector outputs; PNG is retained at the declared export resolution. This page scales the standalone figure to the printable width.",st['small'])]


def introduction(data,st,supplement=False):
    rec=data.get("receipt",{});sem=data.get("semantics",{});nu=data.get("numeric",{})
    stats=rec.get("status_counts",{});idx=nu.get("index",{})
    title="Supplementary evidence aligned with seven RQs" if supplement else "Revised design and seven-RQ reporting"
    story=[Spacer(1,6),heading("MuZero - Connect Four",st["title"]),paragraph(title,st["subtitle"]),
           paragraph(f"Configuration contribution | Reporting revision: 21 November 2026 | ID: {rec.get('reporting_id','not recorded')}",st['small'])]
    story.append(paragraph("This contribution covers one agent-task subject. It does not replace the combined seven-configuration Results or Discussion, establish a controlled RL-versus-MBRL comparison, or certify experimental replication.",st['body']))
    story.append(paragraph("This revision reads byte-pinned saved publication objects and completed amendment handoffs. It does not repeat the original raw-index audit, replay policies, train agents, launch native tests, or add framework adaptations. The seven RQs structure the revised report; they are not a claim of prospective preregistration.",st['body']))
    story.append(paragraph("Current STARLA descriptive and inferential views use selector-v2 only. The original STARLA cohort remains historical and is not pooled with v2. S11/S12 now summarize the eligible original planned comparisons recomputed from current saved tester runs; incomparable time contrasts remain unavailable. Later MDPMorph, CUSUM-RL and muPRL checks retain their separate units and interpretation limits.",st['body']))
    if supplement:
        story.append(paragraph("Stable working IDs S1-S23 retain the Taxi-style reporting organization. Revised table CSVs/JSON, v2 repetition summaries and figure data accompany the PDFs. Large historical raw-index and detailed-audit CSVs remain in the preserved original export. This outputs-only package is not the complete experimental archive.",st['body']))
    else:
        states="; ".join(f"{human(k)}: {number(v)}" for k,v in stats.items())
        story.append(paragraph(f"The original snapshot records {number(rec.get('selected_jobs'))} jobs ({states}) and {number(idx.get('episode_index_rows'))} indexed physical executions. Those historical counts are not rewritten as a new merged campaign. The separately completed STARLA-v2 cohort supplies 50 jobs and 25,000 primary games for its current descriptive views.",st['body']))
        story.append(paragraph("The retained controller is a declared prospective repaired subject. Saved notebook-00 receipts record selected raw-prefix and original-checkpoint byte verification, but do not authenticate complete historical execution lineage or certify native-method validity. The returned full archive remains incomplete; the missing reusable-asset metadata is not an input to these saved-report calculations.",st['body']))
    return story


def placement_story(st):
    rows=[
        {'section':'Introduction / background','material':'Retain the applicability objective and native targets/access assumptions; no controlled model-free versus MBRL claim.'},
        {'section':'Design and protocol','material':'Exact seven RQs; T1-T3 and T5; implementation scope, training/seed details in S1 and S23.'},
        {'section':'Configuration results','material':'RQ1/RQ2/RQ4-RQ7 contribution below; F1-F3, S2-S19. RQ3 requires the later seven-configuration synthesis.'},
        {'section':'Discussion / validity','material':'Separate native and common endpoints, historical and corrected cohorts, activation and consequence, measurement availability and provenance.'},
        {'section':'Conclusion / availability','material':'Defer combined rankings and algorithm-level explanations. Name the actual evaluated variants and disclose the incomplete raw archive.'},
    ]
    return [heading('Where this material belongs',st['h1'],'placement'),
            render_grid([{'key':'section','label':'Manuscript section'},{'key':'material','label':'Placement and boundary'}],rows,'placement',st),
            Spacer(1,8),paragraph('Working T/S/F identifiers are retained for cross-configuration assembly. Taxi is the reporting reference, not a source of Connect Four parameters or results.',st['note'])]


def rq_roadmap(data,st,*,full_questions=True):
    story=[PageBreak(),heading('The updated seven research questions',st['h1'],'seven-rqs')]
    for q in data['revision']['rq_contract']['questions']:
        story.append(heading(q['id']+' - '+q['title'],st['h3']))
        if full_questions: story.append(paragraph(q['question'],st['body']))
        story.append(paragraph('Evidence: '+', '.join(q['evidence'])+'. '+q['interpretation_boundaries'][0],st['small']))
    story.append(paragraph('All questions concern the procedures actually evaluated. Connect Four GMBT is the documented score-function correction variant, not Taxi\'s detached-guidance variant. MDPMorph remains the MR4/MR5 coupled-repeatability subset. No additional adaptation or model-free comparison is introduced.',st['note']))
    return story


def rq_results_story(data,st):
    story=[PageBreak(),heading('Configuration-level findings by RQ',st['h1'],'rq-findings')]
    for q in data['rq_findings']:
        story.append(CondPageBreak(145))
        story.append(heading(q['id']+' - '+q['title'],st['h2'],'findings-'+q['id']))
        for text in q['findings']:story.append(paragraph(text,st['body']))
        story.append(paragraph('Supporting material: '+', '.join(q['evidence'])+'.',st['note']))
    return story


def amendment_story(data,st,supplement=False):
    story=[PageBreak(),heading('Native verification amendment',st['h1'],'native-amendment'),
        paragraph('These later checks have different units and prerequisites. They are not pooled into a common native accuracy rate or added to the original campaign as extra repetitions.',st['body']),
        render_grid([{'key':k,'label':v} for k,v in [('framework','Framework'),('unit','Evaluated unit'),('outcome','Recorded outcome'),('interpretation','What it supports')]],
                    data['revision']['native_amendments'],'native_amendment',st),Spacer(1,9),
        paragraph('The complete saved-record checks, source-member identities and unavailable metrics are in protocol/reporting_amendments.json. A measured subset zero, an inconclusive decision and an unmeasured downstream quantity remain different outcomes.',st['note'])]
    story.append(heading('Corrected STARLA-v2 scope',st['h2']))
    deg=data['revision']['selector_degeneracy']
    story.append(paragraph(f"The corrected selector completed all {deg['runs']} jobs at 500 primary games per job. It remains a bounded task-specific adaptation. Constant guided RF probabilities in {deg['constant_RF_probability_runs']}/{deg['runs']} jobs and all-zero abstraction features in {deg['guided_all_zero_feature_episodes']:,}/{deg['guided_episodes']:,} guided episodes limit claims about useful classifier guidance. The ten repetitions per condition share inherited calibration; they are not independent trained-agent replications.",st['body']))
    if supplement:
        rows=[]
        for r in data['common']:
            if r['framework']=='STARLA':
                rows.append({'condition':human(r['condition']),'runs':r['n_complete_runs'],
                    'mean':f"{r['mean_fr']:.4f}",'sd':f"{r['sd_fr']:.4f}",
                    'first':f"{r['first_failure_execution_median']:g} (range {r['first_failure_execution_minimum']}-{r['first_failure_execution_maximum']})"})
        story.append(render_grid([{'key':k,'label':v} for k,v in [('condition','Condition'),('runs','Runs'),('mean','Mean FR'),('sd','Sample SD'),('first','First failure: median (range)')]],rows,'starla_summary',st))
        story.append(Spacer(1,8))
        recovery=data.get('starla_observation_recovery',{})
        observation_note=('The separately verified observation export supplies clean/sham tactical labels and active marginal first-failure clocks; clock values are in STARLA_v2_first_failure_clocks.csv. These are saved-verdict/event records, not independent trajectory replay.'
                          if recovery.get('status')=='verified_saved_observations' else
                          'Fault-condition matched consequences and labels are saved-verdict summaries; corrected clean/sham tactical labels remain unavailable.')
        story.append(paragraph('Each condition has 5,000 primary games. The first-failure column above uses executed-case order. Corrected pointwise intervals are in S3; eligible planned comparisons are recomputed in S11/S12. '+observation_note,st['note']))
    return story


def reading_rules_story(data,tables,st):
    rules=data['revision']['rq_contract']['status_rules']
    story=[heading('Reading rules and contents',st['h1'],'reading-rules'),
        paragraph('Zero means an applicable measured zero with a valid denominator. Figure codes distinguish OUT (outside the common assay), NE (not evaluated or allocated), UD (required data unavailable), and INC (attempted procedure inconclusive). None means zero. Full table and figure CSVs retain the specific status and reason; the native outcome panel supplies the separate procedure measurements.',st['body'])]
    rows=[{'id':t['id'],'title':t['title'],'rq':', '.join(q['id'] for q in data['revision']['rq_contract']['questions'] if t['id'] in q['evidence']) or 'Design / provenance'} for t in tables if t['placement']=='supplement']
    story.append(render_grid([{'key':'id','label':'Table'},{'key':'title','label':'Contents'},{'key':'rq','label':'RQ / role'}],rows,'contents',st))
    return story


def analysis_closure_story(data,st,supplement=False):
    stat=data['saved_statistics']; oracle=data['saved_oracle_sensitivity']; a=data['availability_audit']
    c=stat['closure_summary']; oc=oracle['closure_summary']; coverage=a['native_role_coverage']
    starla_intervals=[r for r in stat['descriptives'] if r['framework']=='STARLA' and r['endpoint']!='wall_seconds' and r['ci_lower'] is not None]
    rows=[
        {'item':'Original planned non-time comparisons','outcome':f"{c['computed_non_time_contrasts']}/{c['planned_pairwise_rows']-c['unavailable_time_contrasts']} calculated",'scope':'Independent tester-run permutation tests; mean differences, Cliff\'s delta and pointwise bootstrap intervals; all original family members retained.'},
        {'item':'Corrected STARLA mean intervals','outcome':f"{len(starla_intervals)} available",'scope':'Five conditions for each of the two non-time endpoints. Previously omitted calculations, not newly collected observations.'},
        {'item':'Draw-inclusive oracle sensitivity','outcome':f"{oc['common_plus_draw_available_summaries']} summaries available",'scope':'Common failure OR draw, across six methods and five conditions. The declared primary oracle is unchanged.'},
        {'item':'Elapsed-time comparisons','outcome':f"{c['unavailable_time_contrasts']} unavailable",'scope':'Full ten-run cohorts do not meet hardware/clock comparability. No favorable runtime subset or elapsed-time estimate is substituted.'},
    ]
    recovery=data.get('starla_observation_recovery',{})
    recovered=recovery.get('status')=='verified_saved_observations'
    if recovered:
        rows.append({'item':'Recovered STARLA saved observations',
                     'outcome':f"{recovery['eligible_clocks']}/{recovery['clock_records']} eligible discovery clocks; {recovery['complete_primary_label_jobs']} complete label jobs",
                     'scope':f"{recovery['primary_label_records']:,} clean/sham game records reconciled with the completed cohort. No new games or independent trajectory replay; full-cost coverage and time comparability are not restored."})
    story=[PageBreak(),heading('Saved-data analysis closure and availability',st['h1'],'analysis-closure'),
           paragraph('This analysis closes reporting omissions using the saved evidence. It does not make every metric applicable, create native ground truth, or change the experiment to obtain a preferred result.',st['body']),
           render_grid([{'key':k,'label':v} for k,v in [('item','Analysis item'),('outcome','Current status'),('scope','Scope and boundary')]],rows,'analysis_closure',st),Spacer(1,8),
           paragraph(f"The common comparison includes {len(c['protocol']['common_frameworks'])} compatible implementations. Of the {coverage['outside_common_framework_count']} outside that assay, {coverage['frameworks_with_separate_game_role_observations_count']} have separately recorded game-role observations ({coverage['role_condition_groups']} role-condition groups). The remaining framework uses learning-history evidence. Outside this assay does not mean no failures or no native results.",st['body'])]
    availability=[]
    labels={'F1':'F1: common failure rate','F3':'F3: matched common exposure','SF4':'SF4: clean failure types','SF3':'SF3: timer coverage'}
    for artifact,label in labels.items():
        cells=[r for r in a['figure_cells'] if r['artifact']==artifact]
        counts=Counter(r['code'] for r in cells)
        availability.append({'view':label,'numeric':counts.get('',0),'outside':counts.get('OUT',0),
                             'not_evaluated':counts.get('NE',0),'unavailable':counts.get('UD',0),'inconclusive':counts.get('INC',0)})
    story.append(render_grid([{'key':k,'label':v} for k,v in [('view','Figure view'),('numeric','Numeric'),('outside','OUT'),('not_evaluated','NE'),('unavailable','UD'),('inconclusive','INC')]],availability,'availability',st))
    story.append(Spacer(1,7))
    story.append(paragraph('These are presentation-cell counts, not independent observations. The same underlying evidence appears in multiple views; do not add their counts. Numeric includes measured zero. OUT denotes a separate role; NE denotes no allocated/evaluated cell; UD denotes missing required data; INC denotes an attempted inconclusive decision. Full inventory: tables/availability_inventory.csv.',st['note']))
    totals={r['oracle']:r for r in oc['current_totals']}
    primary,expanded=totals['declared_loss_or_illegal'],totals['common_plus_draw']
    extra=expanded['failures']-primary['failures']
    loss_only_note=("Separate loss/illegal flags in the verified STARLA observation export now complete the clean/sham loss-only rows. The recovered clocks and tactical labels come from saved event/verdict records, not inference from fitness scores."
                    if recovered and oc['loss_only_unavailable_run_rows']==0 else
                    f"Loss-only remains unavailable for {oc['loss_only_unavailable_run_rows']} STARLA-v2 clean/sham runs because a negative score does not split terminal losses from illegal actions. No elapsed clocks or tactical labels are recovered from scores.")
    story.append(paragraph(f"Across the version-labelled common cohorts, including draws adds {extra:,} outcomes among {primary['eligible_games']:,} eligible games. This is bookkeeping across procedures, not a pooled framework-effectiveness estimate. Method-condition run means and SD are supplied separately. "+loss_only_note,st['body']))
    if supplement:
        story.extend([PageBreak(),heading('Current native outcome overview',st['h1'],'native-outcomes-overview'),
                      paragraph('All 18 evaluated implementations remain visible. These are version-labelled recorded outputs at their native units, not a common accuracy ranking. Positive alarms, relation violations, statistical rejections, passed properties, inconclusive fits and unmeasured downstream adequacy remain distinct. Full precision and provenance: tables/native_outcome_overview.csv.',st['body']),
                      render_grid([{'key':k,'label':v} for k,v in [('framework','Framework'),('decision_unit','Observed unit'),('observed_outcome','Recorded outcome'),('scope','Interpretation boundary')]],a['native_panel'],'native_overview',st)])
        sensitivity=[]
        for framework in c['protocol']['common_frameworks']:
            for condition in data['revision']['analysis_amendment']['statistics']['conditions']:
                group={r['oracle']:r for r in oracle['summary'] if r['framework']==framework and r['condition']==condition}
                def mean_sd(key):
                    r=group[key]
                    return f"{r['mean_rate']:.4f} +/- {r['sd_rate']:.4f}" if r['mean_rate'] is not None else 'UD: outcome split'
                sensitivity.append({'framework':framework,'condition':human(condition),
                                    'primary':mean_sd('declared_loss_or_illegal'),
                                    'loss_only':mean_sd('loss_only'),'expanded':mean_sd('common_plus_draw')})
        oracle_columns=[{'key':k,'label':v} for k,v in [('framework','Framework'),('condition','Condition'),('primary','Primary mean +/- SD'),('loss_only','Loss-only mean +/- SD'),('expanded','Expanded mean +/- SD')]]
        oracle_scope='Unweighted tester-run mean +/- sample SD; ten complete runs per available row. Primary = terminal loss OR illegal action. Expanded = primary OR draw. Loss-only requires separate labels. This retrospective descriptive check adds no new hypothesis family, does not retune thresholds, and does not prove robustness to untested oracle changes.'
        oracle_source=('Sources: current_oracle_sensitivity_runs.csv and current_oracle_sensitivity_summary.csv. Old STARLA is not pooled. Separate saved fault-condition verdicts and the verified clean/sham observation export support STARLA loss-only; fitness scores alone do not. Draws are all-game outcomes, not extra labels on the declared failing-game subset.'
                       if recovered else
                       'Sources: current_oracle_sensitivity_runs.csv and current_oracle_sensitivity_summary.csv. Old STARLA is not pooled. Explicit fault-condition verdicts support STARLA loss-only there; primary clean/sham score records do not. Draws are all-game outcomes, not extra labels on the declared failing-game subset.')
        # Keep each method's five conditions together, rather than orphaning the
        # final STARLA row on a continuation page.
        for part,start in enumerate(range(0,len(sensitivity),15)):
            story.extend([PageBreak(),heading('Current saved-outcome oracle sensitivity'+(' (continued)' if part else ''),st['h1'],'oracle-sensitivity-'+str(part+1) if part else 'oracle-sensitivity'),
                          paragraph(oracle_scope,st['body']),
                          render_grid(oracle_columns,sensitivity[start:start+15],'oracle_summary',st),Spacer(1,8),
                          paragraph(oracle_source,st['note'])])
    return story


def qualification_story(data,sources,st):
    nu=data.get("numeric",{});idx=nu.get("index",{});stat=nu.get("statistics",{})
    s=data.get("common",[])
    partial=[r for r in s if r.get("n_complete_runs",0)>0 and r.get("n_complete_runs",0)<r.get("selected_jobs",0)]
    story=[heading("Local findings and interpretation limits",st['h1'],"main-qualifications")]
    if partial:
        support="; ".join(f"{r['framework']} / {human(r['condition'])}: {number(r['n_complete_runs'])} of {number(r['selected_jobs'])} complete compatible runs" for r in partial)
        story.append(paragraph(support+". Inconclusive initialization observations remain recorded. Complete-case means may be affected by outcome-dependent attrition; missing intervals are not evidence of zero uncertainty.",st['body']))
    story.append(paragraph('Current S11/S12 calculations use the original independent-tester families with corrected STARLA-v2 replacing the old cohort. All planned comparisons remain visible, including unavailable time contrasts. Original p-values are preserved only in historical records. Exact permutations and bootstrap arithmetic do not establish exchangeability, independent training, full upstream-method fidelity or hardware-invariant causal effects. Intervals are pointwise, and non-rejection does not establish equivalence.',st['body']))
    story.append(paragraph('Actual executed-case indices are retained. A native-only endpoint is not a censored common failure; a missing elapsed clock is not zero time. APFD and APFD-time remain unavailable without a validated fault universe, test-fault matrix, ordering and undetected-fault handling.',st['body']))
    story.append(paragraph("A declared game loss is a behavioral outcome, not proof of an implementation bug. Matched newly failed games, inherited failures, component exercise and native alarms answer different questions. Operational agreement with stored reference fields is not independently validated native detection accuracy.",st['body']))
    fmap={r['framework']:r for r in data.get('fidelity',[])}
    for fw in ["GMBT","MDPMorph","FS","μPRL","CUSUM-RL"]:
        if fw not in fmap:continue
        f=fmap[fw]
        txt=f"<b>{esc(fw)}.</b> {esc(f.get('adaptations',f.get('implemented_procedure','')))} {source_links(fw,sources)}"
        story.append(Paragraph(txt,st['body']))
    story.append(paragraph("Primary-source links identify method scope at the verification level recorded in the source ledger. They are not certificates of full equation-level or upstream-artifact equivalence. Full framework-specific mechanisms, settings and omissions are given in S1.",st['note']))
    return story


def references_story(sources,warning,st,allowed=None):
    chosen=[s for s in sources if allowed is None or s.get('framework') in allowed]
    story=[PageBreak(),heading("Primary-source ledger",st['h1'],'primary-sources')]
    if warning:story.append(paragraph(warning,st['note']))
    for r in chosen:
        title=f"[{r['reference_id']}] {r.get('framework','')} - {r.get('title','Primary source')}"
        story.append(heading(title,st['h3']))
        url=r.get('url','')
        if url:story.append(Paragraph(f'<link href="{html.escape(url,quote=True)}" color="#286A7D">{esc(url)}</link>',st['source']))
        story.append(paragraph("Verified scope: "+human(r.get('verification_level','not recorded'))+". "+r.get('brief_supported_scope',''),st['small']))
    return story


def reviewer_story(protocol_dir,st):
    p=Path(protocol_dir)/'reviewer_comment_map.json'
    if not p.is_file():return [PageBreak(),heading("Reviewer-comment mapping",st['h1']),paragraph("The actual comment map was not supplied to this renderer. No comment IDs or resolution claims are invented.",st['body'])]
    obj=json.loads(p.read_text());comments=obj.get('comments',[])
    rows=[{"id":r.get('comment_id'),"focus":r.get('comment_focus_paraphrase'),
           "status":human(r.get('local_status','pending')),
           "slots":", ".join(r.get('reporting_slots',[])),"page":r.get('source_pdf_page')} for r in comments]
    story=[PageBreak(),heading("Historical reviewer-comment crosswalk",st['h1'],'reviewer-map'),
           paragraph('This preserved original issue map is a locator, not a newly adjudicated closure statement. The RQ and native-verification amendments above supersede affected scientific interpretation; final response-letter decisions require author review.',st['note']),
           paragraph(f"The supplied response document contains {number(len(comments))} mapped IDs. This is a configuration-scoped issue map, not a completed response letter. Full local contributions, missing evidence and deferred combined-manuscript changes are in protocol/reviewer_comment_map.json. Source page numbers refer to the supplied reviewer-response PDF.",st['body'])]
    columns=[{'key':'id','label':'ID'},{'key':'focus','label':'Comment focus (paraphrased)'},{'key':'status','label':'Local scope status'},{'key':'slots','label':'Working slots'},{'key':'page','label':'Page'}]
    story.append(render_grid(columns,rows,'reviewers',st))
    return story


def mapping_story(tables,st):
    rows=[{"id":t['id'],"mapping":t.get('unified_contract_mapping'),"status":human(t.get('status'))} for t in tables]
    return [PageBreak(),heading("Working-ID and unified-contract map",st['h1'],'reporting-map'),
            paragraph("Working T/S identifiers follow the approved Taxi publication inventory. Unified-contract counterparts are a crosswalk, not interchangeable final manuscript table numbers. Combined placement and numbering remain deferred.",st['body']),
            render_grid([{'key':'id','label':'Working ID'},{'key':'mapping','label':'Unified-contract counterpart'},{'key':'status','label':'Contribution status'}],rows,'mapping',st)]


def tex_escape(value):
    s=compact(value)
    replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_\allowbreak{}','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
                  'μ':r'\ensuremath{\mu}','π':r'\ensuremath{\pi}','α':r'\ensuremath{\alpha}','β':r'\ensuremath{\beta}','≠':r'\ensuremath{\neq}','≤':r'\ensuremath{\leq}','≥':r'\ensuremath{\geq}','→':r'\ensuremath{\rightarrow}','×':r'\ensuremath{\times}',
                  '’':"'",'‘':"'",'“':'``','”':"''",'…':'...','\n':r'\newline '}
    # Long hashes remain exact, with discretionary breaks rather than truncation.
    pieces=re.split(r'(https?://[^\s;]+|[0-9a-f]{36,})',s)
    escaped=[]
    for piece in pieces:
        if piece.startswith(('https://','http://')):
            escaped.append(r'\url{'+piece+'}')
        elif re.fullmatch(r'[0-9a-f]{36,}',piece):
            escaped.append(r'\allowbreak{}'.join(piece[i:i+12] for i in range(0,len(piece),12)))
        else:escaped.append(''.join(replacements.get(ch,ch) for ch in piece))
    return ''.join(escaped)


def tex_grid(columns,rows,tid,title=None,label=None):
    fractions=width_fractions(tid,columns)
    # Subtract all internal tabcolsep explicitly; reserve a small rounding margin.
    internal_padding=6*(len(columns)-1)
    spec='@{}'+''.join(r'>{\raggedright\arraybackslash}p{\dimexpr'+f'{.985*x:.5f}'+r'\linewidth-'+f'{internal_padding*x:.3f}'+r'pt\relax}' for x in fractions)+'@{}'
    header=' & '.join(r'\textbf{'+tex_escape(c['label'])+'}' for c in columns)+r' \\'
    out=[r'\begingroup',r'\setlength{\tabcolsep}{3pt}',r'\renewcommand{\arraystretch}{1.18}',r'\small',r'\begin{longtable}{'+spec+'}']
    if title:
        out.insert(1,r'\renewcommand{\thetable}{'+tex_escape(tid)+'}')
        out.append(r'\caption{'+tex_escape(title)+'}'+(r'\label{'+label+'}' if label else '')+r'\\')
    out.extend([r'\toprule',header,r'\midrule',r'\endfirsthead',r'\toprule',header,r'\midrule',r'\endhead',r'\midrule',r'\multicolumn{'+str(len(columns))+r'}{r}{\footnotesize Continued on next page}\\',r'\endfoot',r'\bottomrule',r'\endlastfoot'])
    for r in rows:
        values=[compact(r.get(c['key'])) for c in columns]
        parts=[chunks(v,max(250,int(WIDTH*w*5))) for v,w in zip(values,fractions)]
        for n in range(max(map(len,parts),default=1)):
            out.append(' & '.join(tex_escape(p[n] if n<len(p) else '') for p in parts)+r' \\')
    if not rows:out.append(r'\multicolumn{'+str(len(columns))+r'}{p{.92\linewidth}}{No display-eligible rows; see the stated status and full CSV.}\\')
    out.extend([r'\end{longtable}',r'\endgroup'])
    return '\n'.join(out)


def tex_fragments(tables,data,sources,output_dir):
    out=Path(output_dir)
    outputs=[]
    for placement,name in [('main','Main_Tables.tex'),('supplement','Supplementary_Tables.tex')]:
        selected=[t for t in tables if t['placement']==placement]
        parts=["% Generated from audited typed publication tables; do not hand-edit empirical values.",
               "% Required packages: array, longtable, booktabs, xcolor, hyperref, xurl.",
               "% Full-precision source tables and ID crosswalk are preserved separately."]
        for t in selected:
            if t['id']=='S1':
                parts.append(r'\subsection*{S1. '+tex_escape(t['title'])+'}')
                parts.append(r'\phantomsection\label{tab:connect4-S1}')
                parts.append(tex_escape(t.get('notes',''))+r'\par')
                for fw,rows in s1_blocks(t,data,sources):
                    parts.append(r'\subsubsection*{'+tex_escape(fw)+'}')
                    parts.append(tex_grid([{'key':'field','label':'Aspect'},{'key':'value','label':'Evaluated method and evidence'}],rows,'fidelity'))
            else:
                parts.append(tex_grid(t['columns'],t.get('display_rows',t.get('rows',[])),t['id'],t['title'],'tab:connect4-'+t['id']))
            parts.append(r'\noindent\footnotesize '+tex_escape(t.get('notes',''))+r'\par\normalsize')
            parts.append(r'\noindent\footnotesize Full table: \texttt{'+tex_escape('tables/'+t.get('csv',t['id']+'.csv'))+r'}. Unified-contract counterpart: '+tex_escape(t.get('unified_contract_mapping','not specified'))+r'.\par\normalsize')
            if t['id']=='S3':
                rows=[{**r,'role_endpoint':str(r.get('role'))+' / '+str(r.get('endpoint'))} for r in native_panel_rows(t,data)]
                if rows:
                    parts.append(r'\subsubsection*{S3. Separate native-role observations}')
                    cols=[{'key':k,'label':label} for k,label in [('framework','Framework'),('role_endpoint','Role / endpoint'),('policy_origin','Policy origin'),('verified_executions','Verified'),('observable_failures','Failures'),('observable_failure_fraction','Fraction')]]
                    parts.append(tex_grid(cols,rows,'native_S3'))
                    parts.append(tex_escape(t.get('native_display_note','Pooled descriptive physical observations in separate native cohorts, not clean-policy common FR. Derived-learning aggregation may mix original and mutant contexts. SBF fuzz_reference_replay is a scripted reference sequence, not MuZero policy performance. See full S3 native-role CSV.'))+r'\par')
            if t['id']=='S13':
                clock_display=starla_clock_display(data)
                if clock_display:
                    clock_columns,clock_rows,clock_note=clock_display
                    parts.append(r'\subsubsection*{S13. Recovered STARLA-v2 discovery clocks}')
                    parts.append(tex_grid(clock_columns,clock_rows,'starla_clocks'))
                    parts.append(tex_escape(clock_note)+r'\par')
            parts.append(r'\medskip')
        (out/name).write_text('\n\n'.join(parts)+'\n',encoding='utf-8');outputs.append(name)
        wrapper=name.replace('_Tables.tex','_Tables_Preview.tex')
        preamble=r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=17mm]{geometry}
\usepackage{iftex}
\ifPDFTeX
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\else
\usepackage{fontspec}
\IfFontExistsTF{DejaVu Sans}{\setmainfont{DejaVu Sans}}{\setmainfont{Latin Modern Sans}}
\fi
\usepackage{array,longtable,booktabs,xcolor,graphicx}
\usepackage{hyperref,xurl}
\hypersetup{colorlinks=true,urlcolor=teal,linkcolor=teal}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\emergencystretch}{2em}
\begin{document}
\section*{MuZero - Connect Four: table-fragment preview}
This compiled preview verifies the generated LaTeX table fragments only.
The contribution PDFs are generated independently with ReportLab, not compiled from these fragments.
Working table IDs are retained. Full-precision machine-readable records and verification limits accompany the contribution.
'''
        (out/wrapper).write_text(preamble+'\n\\input{'+name+'}\n\\end{document}\n',encoding='utf-8');outputs.append(wrapper)
    return outputs


def compile_tex_previews(output_dir,timeout=55):
    """Optional called explicitly by QA; build_reports itself never installs tools."""
    out=Path(output_dir)
    engines=[engine for name in ('lualatex','xelatex','pdflatex') if (engine:=shutil.which(name))]
    receipt={'available_engines':engines,'scope':'table-fragment previews, not ReportLab contribution PDFs','runs':[]}
    for stem in ['Main_Tables_Preview','Supplementary_Tables_Preview']:
        if not engines:
            receipt['runs'].append({'stem':stem,'status':'not_compiled','reason':'No TeX engine available'});continue
        attempts=[]
        for engine in engines:
            log_path=out/(stem+'_'+Path(engine).name+'_compile.log')
            try:
                run=subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error',stem+'.tex'],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
                log_path.write_text(run.stdout,encoding='utf-8')
                status='compiled' if run.returncode==0 and (out/(stem+'.pdf')).is_file() else 'failed'
                attempts.append({'engine':engine,'status':status,'return_code':run.returncode,
                    'overfull_warnings':run.stdout.count('Overfull \\hbox'),'log':log_path.name})
                if status=='compiled':break
            except subprocess.TimeoutExpired as exc:
                log_path.write_text((exc.stdout or b'').decode(errors='replace') if isinstance(exc.stdout,bytes) else (exc.stdout or ''),encoding='utf-8')
                attempts.append({'engine':engine,'status':'timeout','log':log_path.name})
        receipt['runs'].append({'stem':stem,'status':attempts[-1]['status'],'attempts':attempts})
    (out/'latex_compile_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def build_reports(tables,data,figures,output_dir,protocol_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    fonts=register_fonts();st=styles();sources,source_warning=source_ledger(protocol_dir,data)
    tablemap={t['id']:t for t in tables}
    required=[f'T{i}' for i in range(1,6)]+[f'S{i}' for i in range(1,24)]
    missing=[i for i in required if i not in tablemap]
    if missing:raise ValueError(f'Missing required publication table slots: {missing}')
    flookup={f.get('id',f['stem'].split('_')[0]):f for f in figures}
    for fid in ['F1','F2','F3','SF1','SF2','SF3','SF4']:
        if fid not in flookup:raise ValueError(f'Missing figure slot: {fid}')
    main=introduction(data,st)
    main.extend(placement_story(st))
    main.extend(rq_roadmap(data,st))
    main.extend([PageBreak(),heading('Design and measurement contract',st['h1'],'design-contract')])
    for tid in [f'T{i}' for i in range(1,6)]:main.extend(table_story(tablemap[tid],data,sources,st))
    main.extend(amendment_story(data,st))
    main.extend(analysis_closure_story(data,st))
    main.extend(rq_results_story(data,st))
    main.extend(qualification_story(data,sources,st))
    main.append(heading('Archival and integration scope',st['h1']))
    main.append(paragraph('The portable reporting path regenerates the presentation from saved publication objects and separately verified amendment handoffs, not the original 64-file raw audit. The full returned archive is incomplete: 20,808 reusable-asset metadata files were not recovered. They are not inputs to these calculations, but their provenance/replication role is not dismissed. Preserve the originals in Drive. Combined subject rankings, seven-configuration Results/Discussion and final journal numbering remain deferred.',st['body']))
    for fid in ['F1','F2','F3']:main.extend(figure_story(flookup[fid],out,st))
    main.extend(references_story(sources,source_warning,st,allowed={'GMBT','MDPMorph','FS','μPRL','CUSUM-RL'}))
    main_name='Connect4_Design_and_Reporting.pdf';mdoc=C4Document(out/main_name,'Design and reporting')
    mdoc.build(main)

    supp=introduction(data,st,supplement=True)
    supp.extend(reading_rules_story(data,tables,st))
    supp.extend(rq_roadmap(data,st))
    supp.extend(amendment_story(data,st,supplement=True))
    supp.extend(analysis_closure_story(data,st,supplement=True))
    supp.append(PageBreak())
    for tid in [f'S{i}' for i in range(1,24)]:supp.extend(table_story(tablemap[tid],data,sources,st))
    for fid in ['SF1','SF2','SF3','SF4']:supp.extend(figure_story(flookup[fid],out,st))
    supp.extend(mapping_story(tables,st));supp.extend(references_story(sources,source_warning,st));supp.extend(reviewer_story(protocol_dir,st))
    supp_name='Connect4_Supplementary.pdf';sdoc=C4Document(out/supp_name,'Supplementary evidence')
    sdoc.build(supp)
    tex=tex_fragments(tables,data,sources,out)
    results=[]
    for name,doc,ids in [(main_name,mdoc,[f'T{i}' for i in range(1,6)]),(supp_name,sdoc,[f'S{i}' for i in range(1,24)])]:
        reader=PdfReader(out/name);text='\n'.join(p.extract_text() or '' for p in reader.pages)
        missing_ids=[tid for tid in ids if tid+'.' not in text]
        if missing_ids:raise ValueError(f'Rendered report is missing table titles: {missing_ids}')
        results.append({'file':name,'pages':len(reader.pages),'sha256':hashlib.sha256((out/name).read_bytes()).hexdigest(),
                        'section_pages':doc.section_pages,'table_title_presence_check':'passed',
                        'generator':'ReportLab','compiled_from_latex':False})
    manifest={'renderer_version':VERSION,'scope':'Connect Four-only contribution, not a combined manuscript or experimental replication',
        'reports':results,'latex_files':tex,'latex_compilation':'Not attempted by build_reports; use compile_tex_previews or explicit TeX engine and record receipt.',
        'font_files':fonts,'figures_displayed':[f['stem'] for f in figures],
        'visual_review_status':'requires rendered-page inspection; text extraction alone is not visual QA',
        'rendering_policy':['All supplied display rows preserved; full machine-readable rows remain in tables/.',
            'S1 uses per-framework mechanism/settings blocks; large shared arrays are explicitly summarized, not copied into prose.',
            'Native S3 role observations are separate from common FR; S23 saved examples are illustrative, not newly collected observations.',
            'Original input objects remain unchanged. Supported current STARLA views use selector-v2 and the original eligible comparison families are recomputed from saved runs; native interpretations remain versioned.',
            'Historical STARLA significance is not reused as current inference. No experiment, policy call, raw-index re-audit, new native adaptation or new hypothesis family is introduced.']}
    (out/'report_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return manifest


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('presentation_dir');p.add_argument('--compile-latex',action='store_true')
    a=p.parse_args();root=Path(a.presentation_dir)
    tables=json.loads((root/'tables/publication_tables.json').read_text())
    data=json.loads((root/'publication_data.json').read_text())
    figures=json.loads((root/'figures/figure_manifest.json').read_text())
    result=build_reports(tables,data,figures,root,root/'protocol')
    if a.compile_latex:result['latex_test']=compile_tex_previews(root)
    print(json.dumps(result,indent=2,ensure_ascii=False))
