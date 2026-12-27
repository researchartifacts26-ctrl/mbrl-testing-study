"""Connect Four figures from audited tables, using the agreed Taxi visual style.

No empirical values are embedded. Missing values retain their status and reason
in the full-precision companion CSV. All axes retain the declared framework order.
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from report_io import ORDER, CONDITIONS, sha256, write_csv, write_json

PALETTE=['#F6FAF9','#E0F0EB','#B9DDD5','#83BDB5','#4C9396','#286A7D']
MISSING='#EBEFF0'
COND={'clean':'Clean','sham':'Sham','dynamics_action_shift':'Dynamics action shift',
      'reward_sign':'Reward sign','backup_player_sign':'Backup player sign'}
SYM={'loss':'Loss','illegal_action':'Illegal action','missed_immediate_win':'Missed immediate win',
     'missed_immediate_block':'Missed immediate block','immediate_blunder':'Immediate blunder'}


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'font.weight':'normal',
        'axes.labelweight':'normal','axes.titleweight':'normal','axes.titlesize':8,
        'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})


def heatmap(data, row_order, column_order, output, stem, caption, *,
            color_label='Percent', vmin=0, vmax=100, annotation='percent', xlabel=True,
            row_labels=None, width=7.16, missing_codes=None):
    style()
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(data)
    if d.duplicated(['row','column']).any():
        raise ValueError(f'Duplicate figure cell in {stem}')
    lookup={(r['row'],r['column']):r for r in d.to_dict('records')}
    arr=np.full((len(row_order),len(column_order)),np.nan)
    all_rows=[]
    for i,row in enumerate(row_order):
        for j,col in enumerate(column_order):
            r=lookup.get((row,col),{'row':row,'column':col,'value':None,'status':'unavailable',
                'reason':'No eligible evidence in this endpoint/cohort','numerator':None,'denominator':None})
            value=r.get('value')
            if value is not None and not pd.isna(value):
                if not vmin-1e-10<=value<=vmax+1e-10:
                    raise ValueError(f'{stem}: out-of-scale value {value}')
                arr[i,j]=float(value)
            r=dict(r)
            if value is None or pd.isna(value):
                classification=(missing_codes or {}).get((row,col),{})
                r['missing_code']=classification.get('code') or 'UD'
                r['missing_reason_category']=classification.get('reason_category','required_data_unavailable')
            else:
                r['missing_code']=''
                r['missing_reason_category']='observed_zero' if float(value)==0 else 'available'
            all_rows.append(r)
    d=pd.DataFrame(all_rows)
    lookup={(r['row'],r['column']):r for r in all_rows}
    has_missing=bool(np.isnan(arr).any())
    extra_bottom=.38 if len(column_order)<=8 and xlabel else 0
    legend_extra=.24 if has_missing else 0
    height=max(2.45,.29*len(row_order)+1.45)+extra_bottom+legend_extra
    left=1.65 if len(column_order)>8 else 1.62
    bottom=((1.04+extra_bottom) if xlabel else .5)+legend_extra
    fig=plt.figure(figsize=(width,height))
    ax=fig.add_axes([left/width,bottom/height,(width-left-.70)/width,(height-bottom-.19)/height])
    cmap=LinearSegmentedColormap.from_list('agreed_soft_teal',PALETTE);cmap.set_bad(MISSING)
    im=ax.imshow(np.ma.masked_invalid(arr),vmin=vmin,vmax=vmax,cmap=cmap,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(column_order)),column_order,rotation=58 if xlabel else 0,ha='right' if xlabel else 'center',rotation_mode='anchor')
    ax.set_yticks(range(len(row_order)),[row_labels.get(r,r) for r in row_order] if row_labels else row_order)
    ax.tick_params(length=0,pad=3)
    ax.set_xticks(np.arange(-.5,len(column_order),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(row_order),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.7)
    ax.tick_params(which='minor',bottom=False,left=False)
    for spine in ax.spines.values():spine.set_visible(False)
    if column_order==ORDER:
        ax.axvline(5.5,color='#879C9C',linewidth=.6)
    for i,row in enumerate(row_order):
        for j,col in enumerate(column_order):
            r=lookup.get((row,col),{})
            value=arr[i,j]
            if np.isnan(value):s=r.get('missing_code','UD')
            elif annotation=='fraction':
                s=f"{int(r['numerator'])}/{int(r['denominator'])}"
            else:s=f'{value:.1f}'
            ax.text(j,i,s,ha='center',va='center',color='white' if not np.isnan(value) and value>68 else '#25383E',
                    fontsize=7 if len(column_order)>12 else 8,fontweight='normal')
    cax=fig.add_axes([(width-.45)/width,bottom/height,.10/width,(height-bottom-.19)/height])
    cb=fig.colorbar(im,cax=cax,ticks=[vmin,(vmin+vmax)/2,vmax]);cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,pad=2,labelsize=7);cb.ax.set_title(color_label,fontsize=7,pad=4,loc='left')
    if has_missing:
        legend='OUT outside common assay | NE not evaluated | UD data unavailable | INC inconclusive'
        fig.text(.025,.10/height,legend,fontsize=6.7,color='#25383E',ha='left',va='bottom')
        caption += ' Missing-cell codes: OUT = outside this common assay; NE = not evaluated/allocated; UD = required data unavailable; INC = inconclusive. None means zero.'
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'{stem}.{ext}',dpi=600)
    plt.close(fig)
    write_csv(out/f'{stem}.csv',d)
    return {'id':stem.split('_')[0],'stem':stem,'caption':caption,'units':color_label,
        'scale':[vmin,vmax],'framework_order':column_order,'row_order':row_order,
        'font':'DejaVu Sans regular 8 pt','width_inches':width,'height_inches':height,
        'png_dpi':600,'data_file':f'{stem}.csv','data_sha256':sha256(out/f'{stem}.csv'),
        'outputs':{ext:{'path':f'{stem}.{ext}','sha256':sha256(out/f'{stem}.{ext}')} for ext in ['pdf','svg','png']},
        'missing':'OUT/NE/UD/INC, with exact status and reason in the CSV; never zero','generation':'audited data only; no embedded empirical arrays'}


def build_figures(data, output_dir):
    figs=[]
    missing_cells=data.get('availability_audit',{}).get('figure_cells',[])
    def codes(artifact):
        return {(r['row'],r['column']):r for r in missing_cells if r['artifact']==artifact}
    common=data['common']
    supported=[r for r in common if r['n_complete_runs']]
    incomplete=[f"{r['framework']} {COND[r['condition']]} n={r['n_complete_runs']}/{r['selected_jobs']}" for r in supported
                if r['n_complete_runs']<r['selected_jobs']]
    support_note=('Incomplete support: '+ '; '.join(incomplete)+'. ') if incomplete else 'All common-cohort runs completed. '
    mdp=[r for r in supported if r['framework']=='MDPFuzz']
    mdp_note=(f"MDPFuzz actual physical games per completed run: {min(r['physical_min'] for r in mdp)}–{max(r['physical_max'] for r in mdp)}. "
              if mdp else '')
    f1=[dict(row=r['condition'],column=r['framework'],value=100*r['mean_fr'] if r['mean_fr'] is not None else None,
             status=r['metric_status'],reason=r['reason'],numerator=r['failures'],denominator=r['eligible_games'],
             complete_runs=r['n_complete_runs'],source='tables/S3.csv',aggregation='unweighted mean of complete tester-run FR')
        for r in common]
    figs.append(heatmap(f1,CONDITIONS,ORDER,output_dir,'F1_connect4_common_outcomes',
        'Mean common loss-or-illegal-action fraction (%) across completed, allocated-cap tester runs. All 18 framework slots are shown. '
        'OUT/NE distinguish separate native-role assays from unallocated conditions; neither means no failures. Separate native-role outcomes are in S3 detail. '+mdp_note+support_note+
        'STARLA uses the separately identified selector-v2 cohort; the original STARLA cohort is superseded, not pooled. All support sizes are in the companion CSV. '
        'GMBT is the score-function correction variant; Indago uses the documented continuation/surrogate transfer. This is not an 18-way ranking.',row_labels=COND,missing_codes=codes('F1')))
    panel=data['panel']
    stages=['component_read','local_component_change','tested_action_sequence_change','new_observable_failure']
    labels={'component_read':'Component\nread','local_component_change':'Local component\nchange',
            'tested_action_sequence_change':'Tested action\nsequence changed','new_observable_failure':'New observable\nfailure'}
    f2=[dict(row=r['condition'],column=labels[r['stage']],value=100*r['rate'] if r['rate'] is not None else None,
        numerator=r['numerator'],denominator=r['denominator'],status=r['status'],reason=r['scope'],source='tables/T4_stage_detail.csv') for r in panel]
    figs.append(heatmap(f2,CONDITIONS[1:],[labels[s] for s in stages],output_dir,'F2_connect4_fault_observability',
        'Stage-specific observations in the fixed held-out matched-start panel. Labels give the actual observed numerator/eligible denominator for each cell. '
        'A local target change, a changed tested action sequence and a newly failed game are distinct endpoints. An observed zero in this small panel '
        'does not imply the fault is harmless elsewhere. The preserved notebook-00 receipts record selected raw-prefix/checkpoint byte checks; these are not repeated here. '
        'This is not native recall and does not count independent trained agents.',annotation='fraction',row_labels=COND))
    f3=[]
    for r in data['matched_summary']:
        f3.append(dict(row=r['condition'],column=r['framework'],value=100*r['runs_with_induced']/r['eligible_runs'] if r['eligible_runs'] else None,
            numerator=r['runs_with_induced'],denominator=r['eligible_runs'],status=r['status'],reason=r['reason'],
            matched_pairs=r['matched_pairs'],source='tables/S4.csv'))
    figs.append(heatmap(f3,CONDITIONS[2:],ORDER,output_dir,'F3_connect4_matched_behavioral_exposure',
        'Completed tester runs with at least one matched newly failed game, divided by eligible completed runs. Color is the percentage; labels retain actual run counts. '
        'Newly failed means the faulty execution fails and its saved matched clean counterpart does not. Inherited failures are separate. '
        'This is matched behavioral exposure, not native fault-detection recall or a count of distinct bugs. Partial runs are excluded, with actual support shown in each cell. '
        'STARLA uses selector-v2 recorded counterpart verdicts; other frameworks retain the base snapshot. Matching reconstruction uses saved verdicts; full paired raw traces remain a verification dependency.',annotation='fraction',row_labels=COND,missing_codes=codes('F3')))
    sym=data['symptoms']
    faults=CONDITIONS[2:]
    rows=[f'{c}/{s}' for c in faults for s in ['loss','immediate_blunder','missed_immediate_block','missed_immediate_win']]
    labels={f'{c}/{s}':COND[c]+'\n'+SYM[s] for c in faults for s in ['loss','immediate_blunder','missed_immediate_block','missed_immediate_win']}
    fsy=[dict(row=f"{r['condition']}/{r['symptom']}",column=r['framework'],value=r['rate']*100 if r['rate'] is not None else None,
             numerator=r['count'],denominator=r['eligible_games'],status=r['status'],reason=r['reason'],source='tables/S17.csv') for r in sym]
    figs.append(heatmap(fsy,rows,ORDER,output_dir,'SF1_connect4_fault_symptoms',
        'Overlapping labels on verified failing games, divided by all common-eligible games from completed tester runs, pooled descriptively within each cell. '
        'All three active fault conditions are displayed, without selecting a favorable condition. STARLA labels are reconstructed from v2 recorded counterpart verdicts, not fresh raw-trace replay. These are symptoms, not root-cause diversity; '
        'labels may co-occur. Full condition and missingness detail are retained in S17.',row_labels=labels,missing_codes=codes('SF1')))
    ttf=data['ttf_summary']
    names=['event_observed','right_censored','unavailable']
    labels={'event_observed':'Common event\nobserved','right_censored':'Common event\nright-censored','unavailable':'Common endpoint\nunavailable'}
    ft=[]
    for r in ttf:
        for s in names:
            ft.append(dict(row=s,column=r['framework'],value=100*r[s]/r['jobs'] if r['jobs'] else None,
                           numerator=r[s],denominator=r['jobs'],status='available',reason='observation-status distribution, not effectiveness rank',source='tables/S13.csv'))
    figs.append(heatmap(ft,names,ORDER,output_dir,'SF2_connect4_first_event_status',
        'Common first-failure observation status by framework across selected jobs. Labels show records/all selected jobs for that framework. '
        'STARLA uses 50 completed selector-v2 jobs; the original initialization-only jobs are historical, not added to this denominator. '
        'No-common-endpoint jobs are unavailable, not censored. Event-count clocks and wall-time availability are separate in the per-run audit. '
        'Native-alarm and independently confirmed native-detection times are not substituted.',annotation='fraction',row_labels=labels))
    fc=[]
    recovered=data.get('starla_observation_recovery',{}).get('status')=='verified_saved_observations'
    for r in data['timing_coverage']:
        known = r.get('complete_timers') is not None
        fc.append(dict(row=r['cohort'],column=r['framework'],value=100*r['complete_timers']/r['jobs'] if r['jobs'] and known else None,
                       numerator=r['complete_timers'],denominator=r['jobs'],status=('available' if r['jobs'] else 'not_applicable') if known else 'unavailable',reason=r['reason'],source='tables/S14_timing_coverage.csv'))
    timer_note=('STARLA-v2 has recovered first-failure active clocks, but these do not certify full-job cost-timer coverage, which remains unavailable. '
                if recovered else
                'STARLA-v2 has observed lower-bound work segments, but comparable full-timer coverage is not certified by the review ZIP and is shown unavailable. ')
    figs.append(heatmap(fc,['main','auxiliary'],ORDER,output_dir,'SF3_connect4_timing_coverage',
        'Job-level coverage of complete timing records, not speed or total campaign elapsed time. Labels show complete timer records / observed jobs. '
        'Auxiliary preparation and counterfactual jobs are separate from tester repetitions. A complete timer does not establish cross-hardware comparability. '
        +timer_note+'Zero auxiliary jobs is NE, not a missing elapsed measurement. Session gaps, historical training and unmeasured tails are listed separately.',annotation='fraction',row_labels={'main':'Main jobs','auxiliary':'Auxiliary jobs'},missing_codes=codes('SF3')))
    b_rows=[f'clean/{s}' for s in ['loss','immediate_blunder','missed_immediate_block','missed_immediate_win']]
    b_labels={f'clean/{s}':SYM[s] for s in ['loss','immediate_blunder','missed_immediate_block','missed_immediate_win']}
    symptom_note=('STARLA-v2 uses the verified saved clean-game observation export: overlapping labels on failing games divided by all 5,000 eligible clean games, not by the failing-game count. No independent trajectory replay is claimed. '
                  if recovered else
                  'STARLA-v2 clean tactical-symptom labels are unavailable in the review ZIP; no historical values or zeros are substituted. ')
    figs.append(heatmap(fsy,b_rows,ORDER,output_dir,'SF4_connect4_clean_symptoms',
        'Clean-condition observable symptom fractions for the eligible common cohort, using the same definitions and style as SF1. '
        'Native statistical, metamorphic, perturbation and learning roles are not silently pooled with this cohort. '
        +symptom_note+'The high loss fraction is conditional on the specified tactical opponent and generated starts; it does not prove an implementation defect.',row_labels=b_labels,missing_codes=codes('SF4')))
    write_json(Path(output_dir)/'figure_manifest.json',figs)
    return figs
