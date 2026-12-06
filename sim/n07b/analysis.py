"""Model-free amplitude slopes and measured temporal decay/growth."""
import numpy as np
from scipy.fft import fft, ifft, next_fast_len

def batch_fit(batches,amplitudes):
    x=np.log(np.asarray(batches,dtype=float));amps=np.asarray(amplitudes,dtype=float)
    if len(amps)!=4 or not np.isfinite(amps).all() or np.any(amps<=0):
        return {'noise_law_slope':None,'slope_r2':None}
    y=np.log(amps);slope,offset=np.polyfit(x,y,1)
    if np.ptp(y)==0:slope=0.
    resid=y-(slope*x+offset)
    r2=1-float(resid@resid)/max(float(np.sum((y-y.mean())**2)),1e-30)
    return {'noise_law_slope':float(slope),'slope_r2':r2}

def decay_fit(z,dt):
    """Fit the complex autocorrelation envelope until it falls below 0.2.

    The lag range comes from the measured trace, not the predicted decay.
    A floor and R2 flag expose short/poorly sampled/nonexponential tails.
    """
    z=np.asarray(z,dtype=complex);z=z-z.mean();n=len(z)
    if n<100 or np.mean(abs(z)**2)<1e-30:
        return {'decay_rate':None,'decay_r2':None,'lags':0}
    f=fft(z,next_fast_len(2*n));acf=ifft(f*f.conj())[:max(3,n//20)]
    acf=acf/np.arange(n,n-len(acf),-1);acf=acf/acf[0].real
    envelope=abs(acf);cross=np.flatnonzero(envelope<.2)
    stop=int(cross[0]) if len(cross) else len(envelope)
    if stop<8:return {'decay_rate':None,'decay_r2':None,'lags':stop}
    indices=np.arange(1,stop);x=indices*dt;y=np.log(envelope[indices])
    slope,offset=np.polyfit(x,y,1);resid=y-(slope*x+offset)
    r2=1-float(resid@resid)/max(float(np.sum((y-y.mean())**2)),1e-30)
    pick=np.unique(np.linspace(0,len(acf)-1,min(200,len(acf))).astype(int))
    return {'decay_rate':float(-slope),'decay_r2':r2,'lags':stop,
            'acf_lag_time':(pick*dt).tolist(),'acf_real':acf[pick].real.tolist(),
            'acf_abs':envelope[pick].tolist(),'acf_reaches_floor':bool(len(cross))}

def growth_fit(z,dt):
    """Fit d|z|²/dt = diffusion + 2*a*|z|² - saturation*|z|⁴.

    a estimates amplitude growth near the fixed point with additive-noise
    drift separated as the intercept. This is a local polynomial diagnostic,
    not a proof of a Hopf bifurcation; block variation flags unreliable signs.
    """
    v=abs(np.asarray(z))**2
    if len(v)<100 or np.mean(v)<1e-30:
        return {'amplitude_growth_rate':None,'growth_block_low':None,'growth_block_high':None}
    def estimate(w):
        scale=np.mean(w);x=w[:-1]/scale;y=np.diff(w)/dt/scale
        X=np.column_stack([np.ones(len(x)),x,x*x])
        coef=np.linalg.lstsq(X,y,rcond=None)[0]
        return float(coef[1]/2)
    full=estimate(v);blocks=[estimate(a) for a in np.array_split(v,8) if len(a)>=100]
    return {'amplitude_growth_rate':full,
            'growth_block_low':float(np.quantile(blocks,.1)) if blocks else None,
            'growth_block_high':float(np.quantile(blocks,.9)) if blocks else None,
            'growth_blocks':blocks,'growth_scope':'local quadratic radial drift; block quantiles are descriptive'}
