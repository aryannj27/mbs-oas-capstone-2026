from __future__ import annotations
from pathlib import Path
from datetime import date
import json, os
import numpy as np

from main import DATA_DIRECTORY, build_default_config
from sofr_curve.calibrator import HybridCurveCalibrator
from sofr_curve.csv_market_data import HistoricalMarketData
from sofr_curve.state import CurveState
from full_history_driver import (
    START_DATE, END_DATE, OUTPUT_DIR, STATE_DIR, _date_audit, _par_swap_curve,
    _six_month_simple_forwards, _quadratic_mpr, _futures_fit_rows, _swap_fit_rows,
)

DAILY_DIR = OUTPUT_DIR / 'daily_results'


def _clean(x):
    if isinstance(x, dict): return {k:_clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [_clean(v) for v in x]
    if isinstance(x, np.ndarray): return [_clean(v) for v in x.tolist()]
    if isinstance(x, (np.floating,np.integer,np.bool_)): return x.item()
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def main():
    history=HistoricalMarketData.from_directory(DATA_DIRECTORY)
    dates,_=_date_audit(history)
    i0=int(os.environ.get('CHUNK_START','0')); i1=int(os.environ.get('CHUNK_END',str(len(dates))))
    dates=dates[i0:i1]
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True); STATE_DIR.mkdir(parents=True,exist_ok=True); DAILY_DIR.mkdir(parents=True,exist_ok=True)
    config=build_default_config(); cal=HybridCurveCalibrator(config,sofr_calendar=history.calendar)
    previous_state=None
    if i0>0:
        all_dates,_=_date_audit(history)
        prev_date=all_dates[i0-1]
        p=STATE_DIR/f'curve_state_{prev_date:%Y%m%d}.json'
        if not p.exists(): raise FileNotFoundError(f'Missing previous state {p}')
        previous_state=CurveState(**json.loads(p.read_text()))
    for n,d in enumerate(dates,i0+1):
        snap=history.snapshot(d); res=cal.calibrate(snap,previous_state=previous_state)
        state=CurveState.from_calibration(snap,res); state.to_json(STATE_DIR/f'curve_state_{d:%Y%m%d}.json')
        stats,actual,fitted,resid=_quadratic_mpr(res.curve)
        fut=_futures_fit_rows(snap,res.curve,res.convexity.sigma,history.calendar)
        sw=_swap_fit_rows(snap,res.curve)
        fe=[]
        for j,v in enumerate(res.effr.curve.levels): fe.append(['EFFR_step',j,float(v)])
        for j,v in enumerate(res.sofr_basis.basis_levels): fe.append(['SOFR_minus_EFFR_basis',j,float(v)])
        for j,v in enumerate(res.sofr_basis.event_amplitudes): fe.append(['funding_event',j,float(v)])
        fe.append(['convexity_sigma',0,float(res.convexity.sigma)])
        futerr=np.array([r['full_rate_error_bp_model_minus_market'] for r in fut],float)
        swerr=np.array([r['error_bp_model_minus_market'] for r in sw],float)
        record={
            'date':d.isoformat(),
            'greville':res.curve.spline_basis.greville_abscissae(),
            'coefficients':res.spline.coefficients,
            'par_swap_curve':_par_swap_curve(snap,res.curve,history.calendar),
            'six_month_forwards':_six_month_simple_forwards(res.curve),
            'mpr_stats':stats,'mpr_actual':actual,'mpr_fit':fitted,'mpr_resid_bp':resid,
            'futures_detail':fut,'swaps_detail':sw,'front_parameters':fe,
            'diagnostics':{
                'n_sofr_futures':len(fut),'n_sofr_swaps':len(sw),
                'futures_rmse_bp':float(np.sqrt(np.mean(futerr**2))),'futures_mae_bp':float(np.mean(abs(futerr))),'futures_max_abs_bp':float(np.max(abs(futerr))),
                'swaps_rmse_bp':float(np.sqrt(np.mean(swerr**2))),'swaps_mae_bp':float(np.mean(abs(swerr))),'swaps_max_abs_bp':float(np.max(abs(swerr))),
                'spline_cost':float(res.spline.cost),'condition_number':float(res.spline.condition_number),
                'r2_unscaled':float(res.spline.r2_value),'r3_unscaled':float(res.spline.r3_value),'tail_slope_unscaled':float(res.spline.tail_slope_value),'temporal_unscaled':float(res.spline.temporal_value),'factor_coherence':float(res.spline.factor_coherence_value),'spline_solver':res.spline.solver_name,
                'join_right_slope':float(res.diagnostics['join_right_slope']),'convexity_sigma':float(res.convexity.sigma),'convexity_success':bool(res.convexity.success),
            }
        }
        (DAILY_DIR/f'{d:%Y%m%d}.json').write_text(json.dumps(_clean(record)),encoding='utf-8')
        previous_state=state
        print(f'[{n:02d}] {d} futMAE={record["diagnostics"]["futures_mae_bp"]:.4f} swapMAE={record["diagnostics"]["swaps_mae_bp"]:.4f} R2={stats["quadratic_R2"]:.6f} MPR={stats["MPR_lambda"]}')

if __name__=='__main__': main()
