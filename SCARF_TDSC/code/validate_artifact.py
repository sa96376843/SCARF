#!/usr/bin/env python3
"""Validate result completeness, numeric macros, citations, and artifact counts."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'

def main():
    checks={}
    r=pd.read_csv(RES/'monthly_metrics.csv')
    s=pd.read_csv(RES/'static_metrics.csv')
    a=pd.read_csv(RES/'ablation_metrics.csv')
    keys=['seed','budget','method','month']
    checks['main_rows_288']=len(r)==288
    checks['main_no_duplicate_rows']=not r.duplicated(keys).any()
    checks['main_12_rows_per_config']=bool((r.groupby(keys[:-1]).size()==12).all())
    checks['main_24_configurations']=r.groupby(keys[:-1]).ngroups==24
    checks['static_rows_12']=len(s)==12
    checks['ablation_rows_60']=len(a)==60 and a.method.nunique()==5
    metric_cols=['auc','tpr_at_1fpr','f1','tpr','fpr','brier','ece']
    checks['finite_main_metrics']=bool(np.isfinite(r[metric_cols].to_numpy()).all())
    q=pd.read_csv(RES/'selected_samples.csv')
    checks['query_ledger_no_duplicates']=not q.duplicated(keys+['index']).any()
    checks['query_counts_match_budgets']=all(len(z)==12*k[1] for k,z in q.groupby(keys[:-1]))
    checks['query_ledger_rows_27600']=len(q)==27600
    main=r[(r.seed==42)&(r.budget==100)].groupby('method')[metric_cols].mean()
    macros=(ROOT/'result_macros.tex').read_text()
    def macro(name):return float(re.search(r'\\newcommand{\\'+name+r'}\{([^}]+)\}',macros).group(1))
    checks['macro_scarf_tpr_matches']=abs(macro('ScarfTPR')-main.loc['SCARF','tpr_at_1fpr'])<5.1e-5
    checks['macro_uncertainty_tpr_matches']=abs(macro('UncertaintyTPR')-main.loc['Uncertainty','tpr_at_1fpr'])<5.1e-5
    tex=(ROOT/'main.tex').read_text()+''.join(p.read_text() for p in (ROOT/'sections').glob('*.tex'))
    bib=(ROOT/'references.bib').read_text()
    bibkeys=set(re.findall(r'@\w+\{([^,]+),',bib))
    cited=set(k for group in re.findall(r'\\cite\{([^}]+)\}',tex) for k in group.split(','))
    checks['bibliography_at_least_48']=len(bibkeys)>=48
    checks['all_bibliography_entries_cited']=bibkeys==cited
    checks['numbered_equations_at_least_30']=len(re.findall(r'\\begin\{equation\}',tex))>=30
    extended=pd.read_csv(ROOT/'results_extended_comparisons/monthly_metrics.csv')
    sensitivity=pd.read_csv(ROOT/'results_extended_sensitivity/monthly_metrics.csv')
    efficiency=pd.read_csv(ROOT/'results_extended_efficiency/monthly_metrics.csv')
    checks['extended_rows_252']=len(extended)==252 and extended.method.nunique()==7
    checks['extended_12_rows_per_config']=bool((extended.groupby(['method','seed','budget']).size()==12).all())
    checks['extended_no_duplicate_rows']=not extended.duplicated(keys).any()
    checks['sensitivity_rows_72']=len(sensitivity)==72 and sensitivity.method.nunique()==6
    checks['efficiency_rows_60']=len(efficiency)==60 and efficiency.method.nunique()==5
    checks['finite_extended_metrics']=bool(np.isfinite(extended[metric_cols].to_numpy()).all())
    checks['finite_sensitivity_metrics']=bool(np.isfinite(sensitivity[metric_cols].to_numpy()).all())
    checks['finite_efficiency_metrics']=bool(np.isfinite(efficiency[metric_cols].to_numpy()).all())
    locked=r[(r.seed==42)&(r.budget==100)&(r.method=='SCARF')].sort_values('month').reset_index(drop=True)
    rerun=efficiency[efficiency.method=='SCARF'].sort_values('month').reset_index(drop=True)
    checks['efficiency_scarf_reproduces_locked_metrics']=bool(np.allclose(
        locked[metric_cols].to_numpy(),rerun[metric_cols].to_numpy(),rtol=0,atol=1e-12))
    checks['extended_comparison_11_alternatives']=len(pd.read_csv(RES/'extended_pairwise_tests.csv'))==11
    em=(ROOT/'extended_result_macros.tex').read_text()
    def emacro(name):return float(re.search(r'\\newcommand{\\'+name+r'}\{([^}]+)\}',em).group(1))
    combined=pd.concat([r[r.budget==100],extended],ignore_index=True)
    seed_means=combined.groupby(['method','seed']).tpr_at_1fpr.mean().groupby('method').mean()
    checks['extended_macro_scarf_tpr_matches']=abs(emacro('ExtScarfMeanTPR')-seed_means['SCARF'])<5.1e-5
    checks['extended_macro_delta_matches']=abs(emacro('ExtDeltaStrongestPP')-100*(seed_means['SCARF']-seed_means.drop('SCARF').max()))<5.1e-5
    timing=pd.read_csv(RES/'extended_efficiency.csv')
    checks['finite_nonnegative_timings']=bool(np.isfinite(timing[['update_fit_seconds_per_month','scoring_ms_per_1000']].to_numpy()).all() and (timing[['update_fit_seconds_per_month','scoring_ms_per_1000']]>=0).all().all())
    checks['data_figures_11']=len(list((ROOT/'figures').glob('fig*.pdf')))==11
    checks['latex_tables_6']=len(list((ROOT/'tables').glob('*.tex')))==6
    checks['removed_ablation_parallel_figure']=not (ROOT/'figures/fig09_ablation_parallel.pdf').exists()
    continuous=['protocol_population.tex','core_performance.tex','robustness_statistics.tex','cost_sensitivity.tex']
    continuous_text=[(ROOT/'tables'/name).read_text() for name in continuous]
    checks['continuous_single_body_tables']=all(t.count(r'\begin{tabular}')==1 and t.count(r'\end{tabular}')==1 for t in continuous_text)
    checks['no_panel_divisions']=not any(re.search(r'Panel [A-D]|\(A\)|\(B\)|\(C\)|\(D\)',t) for t in continuous_text)
    checks['all_pass']=all(v for k,v in checks.items() if k!='all_pass')
    checks={k:bool(v) for k,v in checks.items()}
    report={'checks':checks,'counts':{'main_rows':len(r),'ablation_rows':len(a),'query_rows':len(q),'extended_rows':len(extended),'sensitivity_rows':len(sensitivity),'references':len(bibkeys),'equations':len(re.findall(r'\\begin\{equation\}',tex)),'data_figures':len(list((ROOT/'figures').glob('fig*.pdf'))),'latex_tables':len(list((ROOT/'tables').glob('*.tex')))}}
    (RES/'validation_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not checks['all_pass']:raise SystemExit(1)

if __name__=='__main__':main()
