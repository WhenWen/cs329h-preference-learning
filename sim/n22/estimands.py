"""CPU-only q0070 reconstruction from existing trace-arm sufficient statistics."""
import numpy as np
from scipy.special import expit, logit


def probability_trace_matrix(record):
    """First average eight conditional probabilities per order, then logit-average orders.

    The launch already saved each order's trace_probability_mean, including reused
    trace zero. No new inference is needed. Do not silently clip saturated means:
    such a case requires stable reconstruction from the saved raw trace logits.
    """
    if record.get('trace_count') != 8:
        raise ValueError('Expected exactly eight traces')
    n=len(record['models']);P=np.full((n,n),.5);seen=set()
    for pair in record['pairs']:
        i,j=pair['i'],pair['j']
        if not 0 <= i < j < n or (i,j) in seen:raise ValueError('Duplicate or invalid pair')
        seen.add((i,j));means=[]
        for order in ['first','reverse']:
            score=pair[order]
            if score.get('trace_count')!=8:raise ValueError('Incomplete trace/order cell')
            q=float(score['trace_probability_mean'])
            if not 0<q<1:raise ValueError('Saturated trace probability mean: recover from raw trace logits')
            means.append(q)
        v=float(expit((logit(means[0])-logit(means[1]))/2))
        P[i,j]=v;P[j,i]=1-v
    if len(seen)!=n*(n-1)//2:raise ValueError('Incomplete pair panel')
    return P
