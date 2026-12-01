from __future__ import annotations
from pathlib import Path
import csv, json, math
import numpy as np

from main import DATA_DIRECTORY, build_default_config
from sofr_curve.csv_market_data import HistoricalMarketData
from full_history_driver import OUTPUT_DIR, CSV_DIR, STATE_DIR, PAR_SWAP_MATURITIES, FORWARD_STARTS, MPR_GRID, _date_audit, _write_csv

DAILY_DIR=OUTPUT_DIR/'daily_results'

def val(x):
    return np.nan if x is None else x

def main():
    CSV_DIR.mkdir(parents=True,exist_ok=True)
    history=HistoricalMarketData.from_directory(DATA_DIRECTORY)
    included,audit=_date_audit(history)
    _write_csv(OUTPUT_DIR/'date_audit.csv',['date','status','reason'],audit)
    recs=[]
    for d in included:
        p=DAILY_DIR/f'{d:%Y%m%d}.json'
        if not p.exists(): raise FileNotFoundError(p)
        recs.append(json.loads(p.read_text()))
    r0=recs[0]
    greville=r0['greville']
    spline_labels=[f'beta_{i:02d}_g{g:.6f}Y' for i,g in enumerate(greville)]
    _write_csv(CSV_DIR/'spline_betas.csv',['date',*spline_labels],[[r['date'],*r['coefficients']] for r in recs])
    _write_csv(CSV_DIR/'par_swap_curves.csv',['date',*[f'{x:g}Y' for x in PAR_SWAP_MATURITIES]],[[r['date'],*r['par_swap_curve']] for r in recs])
    _write_csv(CSV_DIR/'six_month_forwards.csv',['date',*[f'{x:g}Y' for x in FORWARD_STARTS]],[[r['date'],*r['six_month_forwards']] for r in recs])
    mpr_keys=list(r0['mpr_stats'].keys())
    _write_csv(CSV_DIR/'mpr_summary.csv',['date',*mpr_keys],[[r['date'],*[val(r['mpr_stats'].get(k)) for k in mpr_keys]] for r in recs])
    labels=[f'{x:.3f}Y' for x in MPR_GRID]
    _write_csv(CSV_DIR/'mpr_actual_forwards.csv',['date',*labels],[[r['date'],*r['mpr_actual']] for r in recs])
    _write_csv(CSV_DIR/'mpr_quadratic_forwards.csv',['date',*labels],[[r['date'],*r['mpr_fit']] for r in recs])
    _write_csv(CSV_DIR/'mpr_residuals_bp.csv',['date',*labels],[[r['date'],*r['mpr_resid_bp']] for r in recs])

    futures=[x for r in recs for x in r['futures_detail']]
    swaps=[x for r in recs for x in r['swaps_detail']]
    fk=list(futures[0]); sk=list(swaps[0])
    _write_csv(CSV_DIR/'sofr_futures_fitting_detail.csv',fk,[[x.get(k) for k in fk] for x in futures])
    _write_csv(CSV_DIR/'sofr_swap_fitting_detail.csv',sk,[[x.get(k) for k in sk] for x in swaps])

    fp=[]
    for r in recs:
        for ptype,idx,v in r['front_parameters']: fp.append([r['date'],ptype,idx,v])
    _write_csv(CSV_DIR/'front_end_parameters.csv',['date','parameter_type','index','value_decimal'],fp)
    dkeys=list(r0['diagnostics'])
    _write_csv(CSV_DIR/'calibration_diagnostics.csv',['date',*dkeys],[[r['date'],*[r['diagnostics'][k] for k in dkeys]] for r in recs])

    # Instrument matrices for workbook convenience.
    contracts=sorted({x['contract'] for x in futures})
    fut_by={(x['date'],x['contract']):x for x in futures}
    fields=[('futures_market_rate','market_futures_rate'),('futures_model_rate','model_full_futures_rate'),('futures_difference_bp','full_rate_error_bp_model_minus_market')]
    for fn,field in fields:
        _write_csv(CSV_DIR/f'{fn}.csv',['date',*contracts],[[r['date'],*[fut_by.get((r['date'],c),{}).get(field,'') for c in contracts]] for r in recs])
    tenors=['1Y','2Y','3Y','4Y','5Y','7Y','10Y','12Y','15Y','20Y','25Y','30Y']
    sw_by={(x['date'],x['tenor']):x for x in swaps}
    fields=[('swap_market_rate','market_rate'),('swap_model_rate','model_par_rate'),('swap_difference_bp','error_bp_model_minus_market')]
    for fn,field in fields:
        _write_csv(CSV_DIR/f'{fn}.csv',['date',*tenors],[[r['date'],*[sw_by.get((r['date'],t),{}).get(field,'') for t in tenors]] for r in recs])

    # Forward-change correlation and PCA, using all 60 simple 6M forwards.
    F=np.asarray([r['six_month_forwards'] for r in recs],float)
    dF=np.diff(F,axis=0)
    corr=np.corrcoef(dF,rowvar=False)
    cov=np.cov(dF,rowvar=False,ddof=1)
    evals,evecs=np.linalg.eigh(cov)
    order=np.argsort(evals)[::-1]; evals=evals[order]; evecs=evecs[:,order]
    explained=evals/evals.sum()
    flabels=[f'{x:g}Y' for x in FORWARD_STARTS]
    _write_csv(CSV_DIR/'forward_change_correlation.csv',['start_year',*flabels],[[flabels[i],*corr[i].tolist()] for i in range(len(flabels))])
    _write_csv(CSV_DIR/'forward_pca_eigenvalues.csv',['PC','eigenvalue','explained_variance','cumulative_explained'],[[i+1,evals[i],explained[i],explained[:i+1].sum()] for i in range(len(evals))])
    _write_csv(CSV_DIR/'forward_pca_loadings.csv',['start_year',*[f'PC{i}' for i in range(1,7)]],[[flabels[i],*evecs[i,:6].tolist()] for i in range(len(flabels))])

    # Summary statistics.
    diag=[r['diagnostics'] for r in recs]
    mprs=np.array([val(r['mpr_stats']['MPR_lambda']) for r in recs],float)
    r2=np.array([r['mpr_stats']['quadratic_R2'] for r in recs],float)
    summary={
        'included_dates':len(recs),'first_date':recs[0]['date'],'last_date':recs[-1]['date'],
        'excluded_dates':[row for row in audit if row[1]=='Excluded'],
        'overall_futures_mae_bp':float(np.mean([d['futures_mae_bp'] for d in diag])),
        'overall_futures_rmse_bp':float(np.sqrt(np.mean([d['futures_rmse_bp']**2 for d in diag]))),
        'max_daily_futures_mae_bp':float(np.max([d['futures_mae_bp'] for d in diag])),
        'overall_swap_mae_bp':float(np.mean([d['swaps_mae_bp'] for d in diag])),
        'overall_swap_rmse_bp':float(np.sqrt(np.mean([d['swaps_rmse_bp']**2 for d in diag]))),
        'max_daily_swap_mae_bp':float(np.max([d['swaps_mae_bp'] for d in diag])),
        'merton_mpr_valid_dates':int(np.isfinite(mprs).sum()),
        'merton_mpr_invalid_dates':int((~np.isfinite(mprs)).sum()),
        'mpr_mean_valid':float(np.nanmean(mprs)),'mpr_std_valid':float(np.nanstd(mprs,ddof=1)),
        'quadratic_R2_mean':float(np.mean(r2)),'quadratic_R2_min':float(np.min(r2)),
        'pca_pc1_explained':float(explained[0]),'pca_pc2_explained':float(explained[1]),'pca_pc3_explained':float(explained[2]),
        'pca_first3_cumulative':float(explained[:3].sum()),
    }
    (OUTPUT_DIR/'summary_statistics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    metadata={'config':str(build_default_config()),'dates':len(recs),'mpr_formula':'sigma=sqrt(-2C), lambda=-B/sigma under mu_P=0'}
    (OUTPUT_DIR/'run_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
