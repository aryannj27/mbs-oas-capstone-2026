# AI collaboration log

**Team:** Aryan Chatterjee, Aryan Jha, Nav Pathak. **Project:** MBS OAS Capstone, Fall 2026.

AI assistants were used to draft code, explanations and report text. Nothing was accepted on the AI's word: every result was checked against an independent number before it was used. The checks were:

- HW3's published OAS, DV01 and Vega01, which V1 reproduces to every digit;
- the exact price of a fixed annuity;
- IO + PO = pass-through, to 1e-14;
- overlaps between the Recursion data universes;
- recovery of known parameters from synthetic data;
- the IO/PO check suite.

The entries below are the AI suggestions those checks led us to correct or reject.

| # | AI suggestion | Outcome | How it was caught | Resolution |
|---|---|---|---|---|
| 1 | The E1/E2 fits keep HW3's burnout β = 8.12 | **Corrected** | λ was fitted to aggregated data with H = 1, so keeping β counted burnout twice | β = 0 in E1/E2; HW3's β is kept only as a bracket (about ±10bp of OAS) |
| 2 | Reconcile the Recursion universes bucket by bucket | **Corrected** | The check showed a 7.8-point gap. Q66377's lowest bucket is open-ended, so the buckets did not match | Compare exact unions of buckets; they agree to 0.1 pt |
| 3 | Re-solve OAS to price 100 at every incentive in the sweep | **Corrected** | Faster refinancing came out with a positive price effect for deep premiums, an artefact of forcing a premium bond to par | Hold each model's base OAS fixed (the HW3 final-figure convention) |
| 4 | Treat each Sobol point and its partner as an i.i.d. pair, and report pair-based SEs and t-statistics on the team paths | **Corrected** | Flagged by the rates owner (A. Chatterjee): scrambled Sobol points are not independent | The loader groups by scramble and reports across-scramble errors only. A single scramble gives point estimates, and all significance claims on the team models were removed |
| 5 | "The LMM−SMM vega gap is largest in the wings" | **Rejected** | The IO/PO check suite: the gap is largest near the money (IO 0.0066–0.0069 vs ≤ 0.0048 in the wings) | The near-the-money result is reported |
| 6 | "Model C reacts to near-term rate moves, where the models agree" | **Rejected** | Splitting the IO vega gap by cash-flow horizon: the 0–3Y contribution is ≈ 0 for both models, and the whole effect comes from years 3–30 | Explained by where each S-curve sits at a given WAC (G = 0.069 for C vs 0.004 for E2 at WAC 6%) |
| 7 | Presentation title: "the PO is vega-neutral at the pool" | **Corrected** | The WAC sweep: the PO's vega is small at the pool only because it changes sign there (±0.02–0.03 at WAC ±25bp) | The claim was narrowed to the pool, with the reason stated |
| 8 | "The LMM−SMM gap is wider at the deep discount" (said about a chart that actually compared prepayment models C vs E2) | **Rejected** | Checked against the plotted data by a team member | The chart's difference is between prepayment models, not rates models; the statement was withdrawn |

Smaller fixes found the same way, such as stale docstrings and a figure title that claimed 2-SE error bars for single-scramble results, were corrected in the code. They are not listed separately.
