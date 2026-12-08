from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss

from .bspline_basis import CubicBSplineBasis

CARDINAL_CUBIC_ROUGHNESS_BLOCK = np.array([
    [1.0/3.0,-1.0/2.0,0.0,1.0/6.0],
    [-1.0/2.0,1.0,-1.0/2.0,0.0],
    [0.0,-1.0/2.0,1.0,-1.0/2.0],
    [1.0/6.0,0.0,-1.0/2.0,1.0/3.0],
],dtype=float)
_CARDINAL_CUBIC_THIRD_VECTOR=np.array([-1.0,3.0,-3.0,1.0],dtype=float)
CARDINAL_CUBIC_THIRD_DERIVATIVE_BLOCK=np.outer(_CARDINAL_CUBIC_THIRD_VECTOR,_CARDINAL_CUBIC_THIRD_VECTOR)


@dataclass(frozen=True)
class StepRoughnessPenalty:
    values: np.ndarray
    t_min: float
    spacing: float = 0.5

    def __post_init__(self):
        v=np.asarray(self.values,dtype=float).copy()
        if v.ndim != 1 or v.size==0 or np.any(~np.isfinite(v)) or np.any(v<0):
            raise ValueError("invalid step penalty values")
        object.__setattr__(self,"values",v)

    @property
    def n_spans(self): return int(self.values.size)
    @property
    def t_max(self): return float(self.t_min+self.n_spans*self.spacing)
    @property
    def midpoints(self): return self.t_min+self.spacing*(np.arange(self.n_spans)+0.5)


def _span_count(t_min,t_max,spacing):
    raw=(t_max-t_min)/spacing; n=int(round(raw))
    if abs(raw-n)>1e-11: raise ValueError("domain must align with spacing")
    return n


def u_shaped_convexity_penalties(
    lambda2_floor: float = 5.0e1,
    lambda2_belly: float = 1.0e5,
    lambda2_front_midpoint: float = 1.5,
    lambda2_front_steepness: float = 2.5,
    lambda2_release_midpoint: float = 6.5,
    lambda2_release_steepness: float = 0.8,
    lambda2_tail: float = 5.0e3,
    lambda2_tail_midpoint: float = 25.0,
    lambda2_tail_steepness: float = 1.0,
    lambda3_short: float = 3.0e1,
    lambda3_long: float = 9.0e7,
    lambda3_midpoint: float = 5.5,
    lambda3_steepness: float = 0.8,
    t_min: float = 2.0,
    t_max: float = 30.0,
    spacing: float = 0.5,
):
    """Exact Treasury production lambda2(t), lambda3(t) schedules.

    The formula and numerical parameters are copied from the validated
    2026-10-04 Treasury production calibrator.  Only the lower integration
    limit changes because the SOFR spline begins at the 2Y front-end join.
    Maturity is still absolute maturity T, not time since the join.
    """
    n=_span_count(t_min,t_max,spacing)
    mids=t_min+spacing*(np.arange(n,dtype=float)+0.5)
    def logistic(a,k):
        return 1.0/(1.0+np.exp(-float(k)*(mids-float(a))))
    front=logistic(lambda2_front_midpoint,lambda2_front_steepness)
    release=logistic(lambda2_release_midpoint,lambda2_release_steepness)
    tail=logistic(lambda2_tail_midpoint,lambda2_tail_steepness)
    lambda2=(float(lambda2_floor)+float(lambda2_belly)*front*(1.0-release)+float(lambda2_tail)*tail)
    third=logistic(lambda3_midpoint,lambda3_steepness)
    lambda3=float(lambda3_short)+(float(lambda3_long)-float(lambda3_short))*third
    return StepRoughnessPenalty(lambda2,t_min,spacing),StepRoughnessPenalty(lambda3,t_min,spacing)


def _active_indices(basis:CubicBSplineBasis, span:int):
    first=int(round((basis.start-basis.knots[0])/basis.knot_spacing))
    knot_index=first+span
    active=np.arange(knot_index-3,knot_index+1,dtype=int)
    if active[0]<0 or active[-1]>=basis.n_basis:
        raise RuntimeError("unexpected production basis boundary")
    return active


def build_step_roughness_matrix(basis:CubicBSplineBasis, penalty:StepRoughnessPenalty):
    if abs(penalty.t_min-basis.start)>1e-12 or abs(penalty.t_max-basis.end)>1e-12 or abs(penalty.spacing-basis.knot_spacing)>1e-12:
        raise ValueError("penalty grid must match spline interior domain")
    R=np.zeros((basis.n_basis,basis.n_basis)); scale=1.0/(basis.knot_spacing**3)
    for j,lam in enumerate(penalty.values):
        a=_active_indices(basis,j)
        R[np.ix_(a,a)] += float(lam)*scale*CARDINAL_CUBIC_ROUGHNESS_BLOCK
    return 0.5*(R+R.T)


def build_step_third_derivative_roughness_matrix(basis:CubicBSplineBasis, penalty:StepRoughnessPenalty):
    if abs(penalty.t_min-basis.start)>1e-12 or abs(penalty.t_max-basis.end)>1e-12 or abs(penalty.spacing-basis.knot_spacing)>1e-12:
        raise ValueError("penalty grid must match spline interior domain")
    R=np.zeros((basis.n_basis,basis.n_basis)); scale=1.0/(basis.knot_spacing**5)
    for j,lam in enumerate(penalty.values):
        a=_active_indices(basis,j)
        R[np.ix_(a,a)] += float(lam)*scale*CARDINAL_CUBIC_THIRD_DERIVATIVE_BLOCK
    return 0.5*(R+R.T)


def terminal_slope_matrix(basis:CubicBSplineBasis,start=25.0,end=30.0,power=2.0,strength=1.0e9):
    """Treasury production tail penalty: strength*int w(T)[f'(T)]^2 dT."""
    if strength==0: return np.zeros((basis.n_basis,basis.n_basis))
    nodes,weights=leggauss(8); Q=np.zeros((basis.n_basis,basis.n_basis)); h=basis.knot_spacing
    n=int(round((basis.end-basis.start)/h))
    for j in range(n):
        l=basis.start+j*h; r=min(l+h,basis.end); lo=max(l,start); hi=min(r,end)
        if hi<=lo: continue
        mid=.5*(lo+hi); half=.5*(hi-lo); t=mid+half*nodes
        qw=half*weights*((t-start)/(end-start))**power
        D=basis.derivative_matrix(t,1)
        Q += D.T@(qw[:,None]*D)
    Q*=strength
    return 0.5*(Q+Q.T)


def movement_factor_projection(basis:CubicBSplineBasis,tau=2.5,strength=1.0):
    """Treasury three-factor day-on-day movement-coherence penalty.

    Factors: 1, exp(-T/tau), (T/tau)exp(-T/tau); rates are scaled to bp
    before squaring, exactly as in the Treasury calibrator.
    """
    if strength==0: return np.zeros((basis.n_basis,basis.n_basis)),np.zeros((3,basis.n_basis))
    nodes,weights=leggauss(8); h=basis.knot_spacing; ts=[]; ws=[]
    n=int(round((basis.end-basis.start)/h))
    for j in range(n):
        l=basis.start+j*h; r=l+h; mid=.5*(l+r); half=.5*(r-l)
        ts.append(mid+half*nodes); ws.append(half*weights)
    t=np.concatenate(ts); w=np.concatenate(ws); B=basis.basis_matrix(t)
    decay=np.exp(-t/tau)
    Phi=np.column_stack([np.ones_like(t),decay,(t/tau)*decay])
    S=B.T@(w[:,None]*B); G=B.T@(w[:,None]*Phi); H=Phi.T@(w[:,None]*Phi)
    score=np.linalg.solve(H,G.T)
    P=0.5*((S-G@score)+(S-G@score).T)
    evals,evecs=np.linalg.eigh(P); evals=np.maximum(evals,0.0); P=(evecs*evals)@evecs.T; P=0.5*(P+P.T)
    K=float(strength)*(10000.0**2)*P
    return K,score


def psd_square_root(R:np.ndarray,tol:float=0.0):
    R=0.5*(np.asarray(R,float)+np.asarray(R,float).T)
    vals,vecs=np.linalg.eigh(R)
    scale=max(1.0,float(np.max(np.abs(vals))))
    neg=100.0*np.finfo(float).eps*scale
    if float(np.min(vals)) < -neg:
        raise ValueError(f"penalty matrix materially indefinite: {float(np.min(vals))}")
    vals=np.maximum(vals,0.0)
    return np.sqrt(vals)[:,None]*vecs.T


def roughness_value(R,c):
    return float(np.asarray(c)@np.asarray(R)@np.asarray(c))

# ---------------------------------------------------------------------------
# Backward-compatible reference utilities used by synthetic/unit tests only.
# Production calibration above uses exact step-block matrices.
# ---------------------------------------------------------------------------
def roughness_matrix(basis:CubicBSplineBasis, derivative_order:int, start:float, end:float, weight_fn=None, quadrature_order:int=8):
    if end<=start: raise ValueError("invalid roughness interval")
    nodes,weights=leggauss(quadrature_order); R=np.zeros((basis.n_basis,basis.n_basis))
    # integrate over uniform interior spans
    for l0,r0 in zip(basis.breaks[:-1],basis.breaks[1:]):
        lo=max(float(l0),float(start)); hi=min(float(r0),float(end))
        if hi<=lo: continue
        mid=.5*(lo+hi); half=.5*(hi-lo); x=mid+half*nodes; w=half*weights
        if weight_fn is not None: w=w*np.asarray(weight_fn(x),float)
        D=basis.derivative_matrix(x,derivative_order); R += D.T@(w[:,None]*D)
    return 0.5*(R+R.T)


def forward_difference_matrix(basis:CubicBSplineBasis,start:float,end:float,weight_fn=None,quadrature_order:int=8):
    return roughness_matrix(basis,0,start,end,weight_fn,quadrature_order)
