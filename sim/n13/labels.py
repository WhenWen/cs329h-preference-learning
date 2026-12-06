"""Conservative finite-horizon labels, distinct from attractor certification."""

def classify(*, state_norm, distance, amplitude, speed, unweighted_residual,
             final_eigenvalue, minimum_probability, drift, recurrent, capped):
    if state_norm<1e-6 and distance<1e-7:
        return 'converged'
    if amplitude<1e-7 and speed<1e-8 and state_norm>1e-5:
        # g_i = p_i * F_i. A small g at tiny p is not a stationary BT fit.
        if unweighted_residual<1e-8 and final_eigenvalue < -1e-8:
            return 'nonuniform_stationary_candidate'
        if minimum_probability<1e-8:
            return 'boundary_slow'
        return 'unresolved'
    if amplitude>1e-5 and abs(drift)<.05 and not capped:
        return 'limit_cycle_candidate' if recurrent else 'persistent_oscillation'
    return 'unresolved'
