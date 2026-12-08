# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Compiled annual co-terminal bond/annuity recursion; no fast-math flags."""
import numpy as np
from libc.math cimport exp, expm1, log


from libc.math cimport NAN, sqrt, isfinite


cdef double rolling_swap_rate(double[::1] bonds, Py_ssize_t row, double anchor,
                              double stub_log_discount, const Py_ssize_t[:,::1] lows,
                              const Py_ssize_t[:,::1] highs, const double[:,::1] weights,
                              const double[:,::1] corrections) noexcept nogil:
    """Use the same reconstructed curve for the floating leg and annual annuity."""
    cdef Py_ssize_t j, lo, hi
    cdef double log_price=0., annuity=0., log_anchor=log(anchor)
    for j in range(lows.shape[1]):
        lo=lows[row,j];hi=highs[row,j]
        log_price=log(bonds[lo])
        if lo!=hi:
            log_price=(1-weights[row,j])*log_price+weights[row,j]*log(bonds[hi])
        log_price+=corrections[row,j]+stub_log_discount-log_anchor
        annuity+=exp(log_price)
    if annuity<=0 or not isfinite(annuity):return NAN
    return -expm1(log_price)/annuity


cdef int reconstruct_three(double[::1] rates, const double[:,:,::1] sigma,
                         Py_ssize_t step, Py_ssize_t first,
                         const Py_ssize_t[::1] lows,const Py_ssize_t[::1] highs,
                         const double[::1] weights,const double[::1] corrections,
                         const double[::1] accruals,
                         double[::1] b,double[::1] a,
                         double[:,::1] eb,double[:,::1] ea,bint with_vol) noexcept nogil:
    cdef Py_ssize_t count=rates.shape[0],factors=sigma.shape[2],i,f,j,lo,hi,lower=max(first,1)
    cdef double numerator,payment,weighted,annuity
    b[count]=1.
    if with_vol:
        eb[count,0]=0.
        eb[count,1]=0.
        eb[count,2]=0.
    for i in range(count-1,lower-1,-1):
        a[i]=b[i+1]
        if i+1<count:a[i]+=a[i+1]
        if with_vol:
            numerator=b[i+1]*eb[i+1,0]
            if i+1<count:numerator+=a[i+1]*ea[i+1,0]
            ea[i,0]=numerator/a[i]
            numerator=b[i+1]*eb[i+1,1]
            if i+1<count:numerator+=a[i+1]*ea[i+1,1]
            ea[i,1]=numerator/a[i]
            numerator=b[i+1]*eb[i+1,2]
            if i+1<count:numerator+=a[i+1]*ea[i+1,2]
            ea[i,2]=numerator/a[i]
        b[i]=1+rates[i]*a[i]
        if b[i]<=0 or not isfinite(b[i]):return 1
        if with_vol:
            eb[i,0]=(1-1/b[i])*(sigma[step,i,0]+ea[i,0])
            eb[i,1]=(1-1/b[i])*(sigma[step,i,1]+ea[i,1])
            eb[i,2]=(1-1/b[i])*(sigma[step,i,2]+ea[i,2])
    if first==0:
        annuity=0.
        if with_vol:
            ea[0,0]=0.
            ea[0,1]=0.
            ea[0,2]=0.
        for j in range(accruals.shape[0]):
            lo=lows[j];hi=highs[j]
            payment=corrections[j]*exp((1-weights[j])*log(b[lo])+weights[j]*log(b[hi]))
            weighted=payment*accruals[j];annuity+=weighted
            if with_vol:
                ea[0,0]+=weighted*((1-weights[j])*eb[lo,0]+weights[j]*eb[hi,0])
                ea[0,1]+=weighted*((1-weights[j])*eb[lo,1]+weights[j]*eb[hi,1])
                ea[0,2]+=weighted*((1-weights[j])*eb[lo,2]+weights[j]*eb[hi,2])
        a[0]=annuity;b[0]=1+rates[0]*annuity
        if b[0]<=0 or not isfinite(b[0]):return 1
        if with_vol:
            ea[0,0]/=annuity
            eb[0,0]=(1-1/b[0])*(sigma[step,0,0]+ea[0,0])
            ea[0,1]/=annuity
            eb[0,1]=(1-1/b[0])*(sigma[step,0,1]+ea[0,1])
            ea[0,2]/=annuity
            eb[0,2]=(1-1/b[0])*(sigma[step,0,2]+ea[0,2])
    return 0


cdef int reconstruct_one(double[::1] rates, const double[:,:,::1] sigma,
                         Py_ssize_t step, Py_ssize_t first,
                         const Py_ssize_t[::1] lows,const Py_ssize_t[::1] highs,
                         const double[::1] weights,const double[::1] corrections,
                         const double[::1] accruals,
                         double[::1] b,double[::1] a,
                         double[:,::1] eb,double[:,::1] ea,bint with_vol,bint specialize_three=True) noexcept nogil:
    cdef Py_ssize_t count=rates.shape[0],factors=sigma.shape[2],i,f,j,lo,hi,lower=max(first,1)
    cdef double numerator,payment,weighted,annuity
    if specialize_three and factors==3:
        return reconstruct_three(rates,sigma,step,first,lows,highs,weights,corrections,accruals,b,a,eb,ea,with_vol)
    b[count]=1.
    if with_vol:
        for f in range(factors):eb[count,f]=0.
    for i in range(count-1,lower-1,-1):
        a[i]=b[i+1]
        if i+1<count:a[i]+=a[i+1]
        if with_vol:
            for f in range(factors):
                numerator=b[i+1]*eb[i+1,f]
                if i+1<count:numerator+=a[i+1]*ea[i+1,f]
                ea[i,f]=numerator/a[i]
        b[i]=1+rates[i]*a[i]
        if b[i]<=0 or not isfinite(b[i]):return 1
        if with_vol:
            for f in range(factors):eb[i,f]=(1-1/b[i])*(sigma[step,i,f]+ea[i,f])
    if first==0:
        annuity=0.
        if with_vol:
            for f in range(factors):ea[0,f]=0.
        for j in range(accruals.shape[0]):
            lo=lows[j];hi=highs[j]
            payment=corrections[j]*exp((1-weights[j])*log(b[lo])+weights[j]*log(b[hi]))
            weighted=payment*accruals[j];annuity+=weighted
            if with_vol:
                for f in range(factors):ea[0,f]+=weighted*((1-weights[j])*eb[lo,f]+weights[j]*eb[hi,f])
        a[0]=annuity;b[0]=1+rates[0]*annuity
        if b[0]<=0 or not isfinite(b[0]):return 1
        if with_vol:
            for f in range(factors):
                ea[0,f]/=annuity
                eb[0,f]=(1-1/b[0])*(sigma[step,0,f]+ea[0,f])
    return 0


def simulate_native(const double[::1] initial_rates,
                    const double[:,:,::1] sigma,
                    const double[:,:,::1] normals,
                    const Py_ssize_t[::1] first_indices,
                    const Py_ssize_t[::1] reset_flags,
                    const double[::1] funding_spans,
                    const Py_ssize_t[::1] expiry_indices,
                    const Py_ssize_t[::1] expiry_states,
                    const Py_ssize_t[::1] quote_expiries,
                    const Py_ssize_t[::1] coupon_offsets,
                    const Py_ssize_t[::1] coupon_lows,
                    const Py_ssize_t[::1] coupon_highs,
                    const double[::1] coupon_weights,
                    const double[::1] coupon_corrections,
                    const double[::1] coupon_accruals,
                    const Py_ssize_t[::1] end_lows,
                    const Py_ssize_t[::1] end_highs,
                    const double[::1] end_weights,
                    const double[::1] end_corrections,
                    const double[::1] strikes,
                    const Py_ssize_t[::1] map_lows,
                    const Py_ssize_t[::1] map_highs,
                    const double[::1] map_weights,
                    const double[::1] map_corrections,
                    const double[::1] map_accruals,
                    double initial_short,double dt,Py_ssize_t expiry_count,
                    const Py_ssize_t[::1] check_expiries, const Py_ssize_t[::1] check_nodes,
                    object bond_plan=None,object variance_plan=None,bint specialize_three=True,
                    bint record_discounts=False,bint record_swap_rates=False,object rolling_plan=None,
                    bint antithetic=True):
    """Entire simulation/payoff loop compiled; return one estimate per draw."""
    cdef Py_ssize_t pairs=normals.shape[0],steps=normals.shape[1],factors=sigma.shape[2]
    cdef Py_ssize_t count=initial_rates.shape[0],quotes=strikes.shape[0]
    cdef Py_ssize_t sides=2 if antithetic else 1
    cdef double path_weight=1./sides
    cdef bint rolling = rolling_plan is not None
    cdef object payoffs=np.zeros((pairs,quotes))
    cdef object checks=np.zeros((pairs,0 if rolling else 2*expiry_count+check_nodes.shape[0]))
    cdef double[:,::1] pv=payoffs,ck=checks
    cdef object discount_buffer = np.zeros((pairs, steps)) if record_discounts else None
    cdef double[:,::1] discounts = discount_buffer
    cdef object swap_buffer = np.empty((pairs, sides, expiry_count if rolling else quotes)) if record_swap_rates else None
    cdef object expiry_discount_buffer = np.empty((pairs, sides, expiry_count)) if record_swap_rates else None
    cdef double[:,:,::1] swap_rates = swap_buffer, expiry_discounts = expiry_discount_buffer
    # One working curve per path; reused across steps and then across paths.
    cdef object rr=np.empty(count),bb=np.empty(count+1),aa=np.empty(count)
    cdef object ebo=np.empty((count+1,factors)),eao=np.empty((count,factors))
    cdef double[::1] rates=rr,b=bb,a=aa
    cdef double[:,::1] eb=ebo,ea=eao
    cdef Py_ssize_t p,side,step,i,f,j,k,first,lower,current,expiry,lo,hi,error=0
    cdef double sign,short,ld,drift,shock,variance,exponent,anchor,discount,annuity,payment,end,swap_pv
    cdef double root_dt=sqrt(dt)
    cdef const Py_ssize_t[:,::1] rolling_lows,rolling_highs
    cdef const double[:,::1] rolling_weights,rolling_corrections
    cdef const double[::1] stub_times,stub_corrections
    if rolling:
        if not record_swap_rates:raise ValueError('Rolling swaps require pathwise observation buffers.')
        rolling_lows,rolling_highs,rolling_weights,rolling_corrections,stub_times,stub_corrections=rolling_plan
    cdef bint reuse_evolution=variance_plan is not None
    cdef const double[:,::1] variances
    cdef object shock_buffer
    cdef double[:,::1] pair_shocks
    if reuse_evolution:
        variances=variance_plan
        # Only one pair's shocks are retained; buffers are local to this call.
        shock_buffer=np.empty((steps,count))
        pair_shocks=shock_buffer
    cdef bint reuse_bonds=bond_plan is not None
    cdef const Py_ssize_t[::1] zcb_offsets,zcb_lows,zcb_highs,coupon_ids,end_ids
    cdef const double[::1] zcb_weights,zcb_corrections
    cdef object zcb_buffer
    cdef double[::1] zcb_prices
    if reuse_bonds:
        zcb_offsets,zcb_lows,zcb_highs,zcb_weights,zcb_corrections,coupon_ids,end_ids=bond_plan
        zcb_buffer=np.empty(zcb_lows.shape[0])
        zcb_prices=zcb_buffer
    with nogil:
        for p in range(pairs):
            if error:break
            for side in range(sides):
                if error:break
                sign=1. if side==0 else -1.
                for i in range(count):rates[i]=initial_rates[i]
                short=initial_short;ld=0.
                for step in range(steps):
                    first=first_indices[step]
                    lower=first-1 if reset_flags[step] else first
                    error=reconstruct_one(rates,sigma,step,lower,map_lows,map_highs,map_weights,map_corrections,map_accruals,b,a,eb,ea,True,specialize_three)
                    if error:break
                    if reset_flags[step]:short=log(b[first-1]/b[first])/funding_spans[step]
                    ld-=short*dt
                    if record_discounts:
                        discounts[p,step]+=path_weight*exp(ld)
                    for i in range(first,count):
                        drift=0.;shock=0.;variance=0.
                        for f in range(factors):
                            drift+=sigma[step,i,f]*(eb[first,f]-ea[i,f])
                            if not reuse_evolution or side==0:
                                shock+=normals[p,step,f]*sigma[step,i,f]
                            if not reuse_evolution:
                                variance+=sigma[step,i,f]*sigma[step,i,f]
                        if reuse_evolution:
                            variance=variances[step,i]
                            if side==0:pair_shocks[step,i]=shock
                            else:shock=pair_shocks[step,i]
                        exponent=(drift-.5*variance)*dt+sign*shock*root_dt
                        rates[i]*=exp(exponent)
                        if rates[i]<=0 or not isfinite(rates[i]):
                            error=2;break
                    if error:break
                    expiry=expiry_indices[step]
                    if expiry<0:continue
                    current=expiry_states[expiry]
                    error=reconstruct_one(rates,sigma,step,current,map_lows,map_highs,map_weights,map_corrections,map_accruals,b,a,eb,ea,False,specialize_three)
                    if error:break
                    anchor=b[current];discount=exp(ld)
                    if record_swap_rates:
                        expiry_discounts[p,side,expiry]=discount
                    if rolling:
                        swap_rates[p,side,expiry]=rolling_swap_rate(
                            b,expiry,anchor,stub_corrections[expiry]-short*stub_times[expiry],
                            rolling_lows,rolling_highs,rolling_weights,rolling_corrections)
                        if not isfinite(swap_rates[p,side,expiry]):error=3;break
                        continue
                    ck[p,2*expiry]+=path_weight*discount
                    ck[p,2*expiry+1]+=path_weight*discount/anchor
                    for k in range(check_nodes.shape[0]):
                        if check_expiries[k]==expiry:
                            ck[p,2*expiry_count+k]+=path_weight*discount*b[check_nodes[k]]/anchor
                    if reuse_bonds:
                        # Exactly one evaluation per distinct payment/end date
                        # on this path and expiry; all contracts share the result.
                        for k in range(zcb_offsets[expiry],zcb_offsets[expiry+1]):
                            lo=zcb_lows[k];hi=zcb_highs[k]
                            if lo==hi:
                                zcb_prices[k]=zcb_corrections[k]*b[lo]/anchor
                            else:
                                zcb_prices[k]=zcb_corrections[k]*exp((1-zcb_weights[k])*log(b[lo])+zcb_weights[k]*log(b[hi]))/anchor
                    for j in range(quotes):
                        if quote_expiries[j]!=expiry:continue
                        annuity=0.
                        for k in range(coupon_offsets[j],coupon_offsets[j+1]):
                            if reuse_bonds:
                                payment=zcb_prices[coupon_ids[k]]
                            else:
                                lo=coupon_lows[k];hi=coupon_highs[k]
                                payment=coupon_corrections[k]*exp((1-coupon_weights[k])*log(b[lo])+coupon_weights[k]*log(b[hi]))/anchor
                            annuity+=payment*coupon_accruals[k]
                        if reuse_bonds:
                            end=zcb_prices[end_ids[j]]
                        else:
                            lo=end_lows[j];hi=end_highs[j]
                            end=end_corrections[j]*exp((1-end_weights[j])*log(b[lo])+end_weights[j]*log(b[hi]))/anchor
                        swap_pv=1-end-strikes[j]*annuity
                        if swap_pv>0:pv[p,j]+=path_weight*discount*swap_pv
                        if record_swap_rates:
                            swap_rates[p,side,j]=(1-end)/annuity
    if error:raise FloatingPointError(f'Invalid state in native simulation (code {error}); no paths discarded.')
    if not np.all(np.isfinite(payoffs)) or not np.all(np.isfinite(checks)):
        raise FloatingPointError('Nonfinite native simulation outputs.')
    outputs = (payoffs, checks, discount_buffer) if record_discounts else (payoffs, checks)
    if record_swap_rates:
        if not np.all(np.isfinite(swap_buffer)) or not np.all(np.isfinite(expiry_discount_buffer)):
            raise FloatingPointError('Nonfinite native swap-rate observations.')
        outputs += (swap_buffer, expiry_discount_buffer)
    return outputs



from libc.math cimport log1p


def simulate_lmm_three(const double[::1] initial_rates,
                       const double[:,:,::1] sigma,
                       const double[:,::1] variances,
                       const double[:,:,::1] normals,
                       const Py_ssize_t[::1] first_indices,
                       const Py_ssize_t[::1] periods,
                       const Py_ssize_t[::1] expiry_indices,
                       const Py_ssize_t[::1] expiry_states,
                       const Py_ssize_t[::1] quote_expiries,
                       const Py_ssize_t[::1] coupon_offsets,
                       const Py_ssize_t[::1] coupon_nodes,
                       const double[::1] coupon_accruals,
                       const Py_ssize_t[::1] end_nodes,
                       const double[::1] strikes,
                       double delta,double dt,Py_ssize_t expiry_count,
                       const Py_ssize_t[::1] check_expiries, const Py_ssize_t[::1] check_nodes,
                       bint record_discounts=False,bint record_swap_rates=False,object rolling_plan=None,
                       bint antithetic=True):
    """Three-factor spot LMM; full monthly drift, no inner parallelism.

    One forward discount curve is built per path/expiry and shared by quotes.
    Deterministic variance is supplied once; Gaussian projections are reused
    with opposite signs within each antithetic pair.
    """
    if sigma.shape[2]!=3 or normals.shape[2]!=3:
        raise ValueError('The native LMM kernel requires exactly three factors.')
    cdef Py_ssize_t pairs=normals.shape[0],steps=normals.shape[1],count=initial_rates.shape[0]
    cdef Py_ssize_t quotes=strikes.shape[0],p,side,step,i,j,k,first,period,expiry,current,error=0
    cdef Py_ssize_t sides=2 if antithetic else 1
    cdef double path_weight=1./sides
    cdef bint rolling = rolling_plan is not None
    cdef object payoff_buffer=np.zeros((pairs,quotes))
    cdef object check_buffer=np.zeros((pairs,0 if rolling else 2*expiry_count+check_nodes.shape[0]))
    cdef double[:,::1] pv=payoff_buffer,checks=check_buffer
    cdef object discount_buffer = np.zeros((pairs, steps)) if record_discounts else None
    cdef double[:,::1] discounts = discount_buffer
    cdef object swap_buffer = np.empty((pairs, sides, expiry_count if rolling else quotes)) if record_swap_rates else None
    cdef object expiry_discount_buffer = np.empty((pairs, sides, expiry_count)) if record_swap_rates else None
    cdef double[:,:,::1] swap_rates = swap_buffer, expiry_discounts = expiry_discount_buffer
    cdef object rate_buffer=np.empty(count),bond_buffer=np.empty(count+1),shock_buffer=np.empty((steps,count))
    cdef double[::1] rates=rate_buffer,bonds=bond_buffer
    cdef double[:,::1] pair_shocks=shock_buffer
    cdef double root_dt=sqrt(dt),sign,ld,short,weighted,c0,c1,c2,s0,s1,s2,drift,shock,exponent,annuity,swap_pv,discount,log_bond
    cdef const Py_ssize_t[:,::1] rolling_lows,rolling_highs
    cdef const double[:,::1] rolling_weights,rolling_corrections
    cdef const double[::1] stub_times,stub_corrections
    if rolling:
        if not record_swap_rates:raise ValueError('Rolling swaps require pathwise observation buffers.')
        rolling_lows,rolling_highs,rolling_weights,rolling_corrections,stub_times,stub_corrections=rolling_plan
    with nogil:
        for p in range(pairs):
            if error:break
            for side in range(sides):
                if error:break
                sign=1. if side==0 else -1.
                for i in range(count):rates[i]=initial_rates[i]
                ld=0.
                for step in range(steps):
                    first=first_indices[step];period=periods[step]
                    short=log1p(delta*rates[period])/delta
                    ld-=short*dt
                    if record_discounts:
                        discounts[p,step]+=path_weight*exp(ld)
                    c0=0.;c1=0.;c2=0.
                    for i in range(first,count):
                        s0=sigma[step,i,0];s1=sigma[step,i,1];s2=sigma[step,i,2]
                        weighted=delta*rates[i]/(1+delta*rates[i])
                        c0+=weighted*s0;c1+=weighted*s1;c2+=weighted*s2
                        drift=c0*s0+c1*s1+c2*s2
                        if side==0:
                            shock=normals[p,step,0]*s0+normals[p,step,1]*s1+normals[p,step,2]*s2
                            pair_shocks[step,i]=shock
                        else:shock=pair_shocks[step,i]
                        exponent=(drift-.5*variances[step,i])*dt+sign*shock*root_dt
                        rates[i]*=exp(exponent)
                        if rates[i]<=0 or not isfinite(rates[i]):error=1;break
                    if error:break
                    expiry=expiry_indices[step]
                    if expiry<0:continue
                    current=expiry_states[expiry];discount=exp(ld)
                    if record_swap_rates:
                        expiry_discounts[p,side,expiry]=discount
                    bonds[current]=1.;log_bond=0.
                    for i in range(current,count):
                        log_bond-=log1p(delta*rates[i])
                        # Match the reference log-discount reconstruction. Very
                        # small positive prices can round to zero in double
                        # precision; no rates are clipped and no paths dropped.
                        bonds[i+1]=exp(log_bond)
                        if not isfinite(log_bond) or not isfinite(bonds[i+1]):error=2;break
                    if error:break
                    if rolling:
                        swap_rates[p,side,expiry]=rolling_swap_rate(
                            bonds,expiry,1.,stub_corrections[expiry]-short*stub_times[expiry],
                            rolling_lows,rolling_highs,rolling_weights,rolling_corrections)
                        if not isfinite(swap_rates[p,side,expiry]):error=3;break
                        continue
                    checks[p,2*expiry]+=path_weight*discount
                    checks[p,2*expiry+1]+=path_weight*discount*bonds[count]
                    for k in range(check_nodes.shape[0]):
                        if check_expiries[k]==expiry:
                            checks[p,2*expiry_count+k]+=path_weight*discount*bonds[check_nodes[k]]
                    for j in range(quotes):
                        if quote_expiries[j]!=expiry:continue
                        annuity=0.
                        for k in range(coupon_offsets[j],coupon_offsets[j+1]):
                            annuity+=coupon_accruals[k]*bonds[coupon_nodes[k]]
                        swap_pv=1-bonds[end_nodes[j]]-strikes[j]*annuity
                        if swap_pv>0:pv[p,j]+=path_weight*discount*swap_pv
                        if record_swap_rates:
                            swap_rates[p,side,j]=(1-bonds[end_nodes[j]])/annuity
    if error:raise FloatingPointError(f'Invalid native LMM state (code {error}); no paths discarded.')
    if not np.all(np.isfinite(payoff_buffer)) or not np.all(np.isfinite(check_buffer)):
        raise FloatingPointError('Nonfinite native LMM outputs.')
    outputs = (payoff_buffer, check_buffer, discount_buffer) if record_discounts else (payoff_buffer, check_buffer)
    if record_swap_rates:
        if not np.all(np.isfinite(swap_buffer)) or not np.all(np.isfinite(expiry_discount_buffer)):
            raise FloatingPointError('Nonfinite native LMM swap-rate observations.')
        outputs += (swap_buffer, expiry_discount_buffer)
    return outputs
