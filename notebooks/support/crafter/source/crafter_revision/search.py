"""Dispatch for eleven source-defined search/testing frameworks.

No callable is a random-fallback replacement. Scientific preconditions are
recorded with their reason and remain distinct from an implementation error.
"""
from ._search_common import ScientificPrecondition, state_init, finish
from .search_basic import run_qd, run_mdpfuzz, run_curefuzz
from .search_models import run_indago, run_gmbt, run_dlbt, run_starla
from .search_oracles import run_nr, run_sbf, run_pi_fuzz, run_mdpmorph

DISPATCH={'DLBT':run_dlbt,'QD-Testing':run_qd,'STARLA':run_starla,'Indago':run_indago,
          'NR-RL':run_nr,'SBF':run_sbf,'MDPFuzz':run_mdpfuzz,'pi-Fuzz':run_pi_fuzz,
          'GMBT':run_gmbt,'CureFuzz':run_curefuzz,'MDPMorph':run_mdpmorph}

def run_framework(ctx,state=None):
    if ctx.framework not in DISPATCH:raise ValueError(f'Unknown search framework {ctx.framework!r}')
    try:return DISPATCH[ctx.framework](ctx,state)
    except ScientificPrecondition as exc:
        # Preserve actual supplied state; do not assert any failed work completed.
        ctx.set_status(exc.status,str(exc))
        ctx.emit_decision({'claim':'framework_precondition','native_alarm':None,'unit':'framework_run','truth':None,
                           'status':exc.status,'reason':str(exc),'framework':ctx.framework})
        return getattr(ctx,'latest_state',state) or state_init(state,ctx.framework)

def default_settings():
    """Expose every prospective scientific setting to the frozen workload plan."""
    return {
      'QD-Testing':{'initialization_executions':50,'descriptor_bins':[10,11]},
      'MDPFuzz':{'initialization_executions':60,'components':10,'gamma':.01,'tau':.01,'covariance_floor':.001},
      'CureFuzz':{'initialization_executions':60,'hidden':64,'output':64,'learning_rate':.0001,'l2':.0001,'alpha':.1,'beta':1.,'gamma':1.,'novelty_threshold':1.},
      'Indago':{'history_discard_fraction':.3,'epochs':100,'learning_rate':.0003,'hidden':32,'neighbors':10,'hc_steps':25,'batch_size':64},
      'GMBT':{'initialization_executions':60,'initial_fit_steps':2000,'tune_fit_steps':100,'diffusion_steps':50,'learning_rate':.0003,'tuning_interval':50,'normal_refresh':20,'novelty_lambda':.1,'terminal_bins':[9,9,9,9,10,10,22,10]},
      'DLBT':{'epsilon':.05,'aalpy_version':'2.0.0','setup_steps':150,'targets':['low_health','low_food','low_drink'],'alpha':.05,'comparison_subject':'clean','max_runs_per_target':None},
      'STARLA':{'initialization_executions':50,'population_size':30,'abstraction_width':.5,'trees':100,'crossover_probability':.75,'mutation_probability':.1},
      'NR-RL':{'epsilon':[.025,.05,.1],'gradient_methods':['fgsm','pgd'],'pgd_steps':25},
      'SBF':{'dfs_executions':100,'native_setup_max_steps':None,'goal_achievements':1,'boundary_executions':60,'interval':1,'fuzz_population':12,'fuzz_executions':60,'transition_repetitions':1,'safety_executions':80,'crossover_probability':.25,'mutation_stop_probability':.2,'mutation_effect_size':5,'max_mutation_operations':100,'coverage_weight':2.,'positive_reward_weight':1.5,'negative_reward_weight':1.,'performance_prefix_step':5},
      'MDPMorph':{'relation':'MR4','threshold':0.,'numerical_tolerance':0.,'threshold_manifest':None},
      'pi-Fuzz':{'pool_executions':60,'walk_length':5,'distance_threshold':.25,'oracle_trials':5}
    }
