from __future__ import annotations

"""Excel exporter for the full-history SOFR/OIS analysis.

This companion module is called by run_full_history.py after full_history_driver.py
has written the transparent CSV intermediates.  It uses XlsxWriter so the package
is portable in a normal local VS Code environment.
"""

from pathlib import Path
import csv, math, json
import xlsxwriter

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "full_history_outputs" / "csv"
OUT = ROOT / "full_history_outputs"


def _read(name):
    with (CSV_DIR/name).open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def _num(x):
    if x == "": return None
    try:
        y=float(x)
        return y if math.isfinite(y) else None
    except Exception:
        return x


def _formats(wb):
    return {
        "title": wb.add_format({"bold":True,"font_size":14,"font_color":"#FFFFFF","bg_color":"#17365D","align":"left"}),
        "header": wb.add_format({"bold":True,"font_color":"#FFFFFF","bg_color":"#1F4E78","border":1,"align":"center"}),
        "date": wb.add_format({"num_format":"yyyy-mm-dd","border":1}),
        "rate": wb.add_format({"num_format":"0.0000%;[Red](0.0000%);-","border":1}),
        "bp": wb.add_format({"num_format":"0.000;[Red](0.000);-","border":1}),
        "num": wb.add_format({"num_format":"0.000000;[Red](0.000000);-","border":1}),
        "text": wb.add_format({"border":1}),
    }


def _matrix(wb, name, title, rows, mode="num"):
    ws=wb.add_worksheet(name[:31]); ws.hide_gridlines(2); f=_formats(wb)
    ncol=len(rows[0]); ws.merge_range(0,0,0,ncol-1,title,f["title"])
    for j,h in enumerate(rows[0]): ws.write(1,j,h,f["header"])
    for i,row in enumerate(rows[1:],2):
        for j,x in enumerate(row):
            if j==0:
                try:
                    from datetime import datetime
                    ws.write_datetime(i,j,datetime.strptime(x,"%Y-%m-%d"),f["date"])
                except Exception: ws.write(i,j,x,f["text"])
            else:
                v=_num(x)
                if v is None: ws.write_blank(i,j,None,f[mode])
                elif isinstance(v,(float,int)): ws.write_number(i,j,v,f[mode])
                else: ws.write(i,j,v,f["text"])
    ws.freeze_panes(2,1); ws.set_column(0,0,13); ws.set_column(1,ncol-1,14)
    return ws


def export_all():
    OUT.mkdir(parents=True,exist_ok=True)
    # 01
    with xlsxwriter.Workbook(OUT/"01_Curve_Parameters.xlsx") as wb:
        _matrix(wb,"Spline Betas","SOFR/OIS Cubic B-Spline Coefficients — Exact Treasury Specification",_read("spline_betas.csv"),"rate")
        _matrix(wb,"Front End Parameters","SOFR/OIS Front-End Parameters",_read("front_end_parameters.csv"),"num")
        _matrix(wb,"Lambda Schedules","Exact Treasury Production lambda2(t) and lambda3(t)",_read("lambda_schedules.csv"),"num")
    # 02
    with xlsxwriter.Workbook(OUT/"02_Par_SOFR_Swap_Curves.xlsx") as wb:
        _matrix(wb,"Par Swap Curves","Synthetic SOFR/OIS Par Swap Curves — Exact Treasury-Regularized Spline",_read("par_swap_curves.csv"),"rate")
    # 03
    with xlsxwriter.Workbook(OUT/"03_SOFR_Futures_and_Swap_Fitting_Results.xlsx") as wb:
        for s,fn,title,mode in [
            ("Futures Market Rate","futures_market_rate.csv","SOFR Futures — Market Futures Rates","rate"),
            ("Futures Model Rate","futures_model_rate.csv","SOFR Futures — Model-Implied Futures Rates","rate"),
            ("Futures Difference bp","futures_difference_bp.csv","SOFR Futures — Model Minus Market (bp)","bp"),
            ("Swap Market Rate","swap_market_rate.csv","SOFR Swaps — Market Par Rates","rate"),
            ("Swap Model Rate","swap_model_rate.csv","SOFR Swaps — Model Par Rates","rate"),
            ("Swap Difference bp","swap_difference_bp.csv","SOFR Swaps — Model Minus Market (bp)","bp")]:
            _matrix(wb,s,title,_read(fn),mode)
        _matrix(wb,"Futures Detail","SOFR Futures Fitting Detail",_read("sofr_futures_fitting_detail.csv"),"num")
        _matrix(wb,"Swap Detail","SOFR Swap Fitting Detail",_read("sofr_swap_fitting_detail.csv"),"num")
    # 04
    with xlsxwriter.Workbook(OUT/"04_Six_Month_Forwards.xlsx") as wb:
        _matrix(wb,"6M Forwards","Six-Month Simple Forward Rates",_read("six_month_forwards.csv"),"rate")
        _matrix(wb,"Forward Change Correlation","Correlation Matrix of Daily Changes in 6M Forwards",_read("forward_change_correlation.csv"),"num")
        _matrix(wb,"PCA Eigenvalues","PCA of Daily Changes in 6M Forwards",_read("forward_pca_eigenvalues.csv"),"num")
        _matrix(wb,"PCA Loadings","First Six PCA Loading Vectors",_read("forward_pca_loadings.csv"),"num")
    # 05
    with xlsxwriter.Workbook(OUT/"05_Merton_MPR_10Y20Y.xlsx") as wb:
        summary=_read("mpr_summary.csv")
        _matrix(wb,"MPR Summary","Merton 10Y–20Y Quadratic and Market Price of Risk Summary",summary,"num")
        _matrix(wb,"Actual Forward 10-20","Actual Instantaneous SOFR Forwards: 10Y–20Y",_read("mpr_actual_forwards.csv"),"rate")
        _matrix(wb,"Quadratic Fit 10-20","Quadratic Fit to Instantaneous SOFR Forwards: 10Y–20Y",_read("mpr_quadratic_forwards.csv"),"rate")
        _matrix(wb,"Residual bp","Actual Minus Quadratic Fit (bp): 10Y–20Y",_read("mpr_residuals_bp.csv"),"bp")
        ws=wb.add_worksheet("Methodology"); f=_formats(wb)
        notes=[
            ("Quadratic fit","f(T)=A+B T+C T^2 on 10Y–20Y"),
            ("Centered form","f(T)=L15+S15(T-15)+C(T-15)^2"),
            ("Merton volatility","sigma_M=sqrt(-2C), only when C<0"),
            ("MPR assumption","mu_P=0 at long horizons"),
            ("Market price of risk","lambda_M=-B/sigma_M=-(S15-30C)/sigma_M"),
        ]
        ws.merge_range(0,0,0,1,"Methodology",f["title"])
        for i,(a,b) in enumerate(notes,2): ws.write(i,0,a,f["header"]); ws.write(i,1,b,f["text"])
        # centered sheet + charts
        hdr=summary[0]; cols=["date","L15_decimal","S15_bp_per_year","C_bp_per_year2","sigma_M_bp_per_sqrt_year","MPR_lambda","quadratic_R2","quadratic_RMSE_bp"]
        ii=[hdr.index(c) for c in cols]; centered=[cols]+[[r[j] for j in ii] for r in summary[1:]]
        ws2=_matrix(wb,"Centered 15Y Parameters","15Y-Centered Merton Parameters",centered,"num")
        n=len(centered)
        for title,col,pos in [("15Y Forward Level (L15)",1,"J2"),("Merton Market Price of Risk",5,"J20")]:
            chart=wb.add_chart({"type":"line"}); chart.add_series({"name":title,"categories":["Centered 15Y Parameters",2,0,n,0],"values":["Centered 15Y Parameters",2,col,n,col]}); chart.set_title({"name":title}); chart.set_legend({"none":True}); ws2.insert_chart(pos,chart)
    # 06
    with xlsxwriter.Workbook(OUT/"06_Calibration_Diagnostics.xlsx") as wb:
        _matrix(wb,"Calibration Diagnostics","Historical Calibration Diagnostics",_read("calibration_diagnostics.csv"),"num")
        with (OUT/"date_audit.csv").open(newline="",encoding="utf-8") as f: audit=list(csv.reader(f))
        _matrix(wb,"Date Audit","Complete Cross-Section Date Audit",audit,"text")
    return OUT

if __name__=="__main__": export_all()
