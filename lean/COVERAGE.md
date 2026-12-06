# Coverage of the main paper and its appendices

The 27 rows below follow the order of theorem, proposition, lemma, and corollary environments compiled by `main.tex` at manuscript revision `0dc6f265235ee8befe530c3d787ab95a846e732a`. The IPO equilibrium and mixing clauses share one theorem environment. Five planar lemmas enter the main appendix through `proofs/planar-argument.tex`. The separate proof companion is outside this inventory.

| Manuscript label | Result | Status | Lean declarations or outstanding claims |
| --- | --- | --- | --- |
| `mthm:T2a`, `mthm:T2d` | IPO equilibrium and sensitivity to mixing | Proved | `ipo_fixed_point`, `nash_iff_response`, `mixed_ipo_gap_bound`, `sharp_mixing_example` |
| `mthm:T2b` | DPO targets and exploitability | Proved | `dpo_on_policy_target`, `dpo_exploitability_bound`, `dpo_limit` |
| `prop:damped-on-policy` | Small policy steps | Proved | `on_policy_small_steps` establishes local geometric convergence for sufficiently small logit steps at the IPO and DPO equilibria. `damped_policy_logits` identifies the policy-coordinate update and `fixed_pool_exponential` gives the fixed-pool case. |
| `mthm:T4c` | RLHF instability window | Proved | `balanced_rlhf_exponential` and `balanced_rlhf_unstable` establish nonlinear behavior of the actual coupled flow on both strict sides of the stated operator-norm threshold. |
| `mthm:T5a` | IPO history averaging | Proved | `ipo_history_wellposed`, `history_gap_deriv`, `ipo_history_from_start` |
| `mthm:T5c3` | Three-item DPO history convergence | Partial | The exact BT case has a closed-form trajectory and global attraction in `BradleyTerryHistory.lean`. The general non-BT case remains. |
| `mthm:T1` | Weighted BT ranking | Proved | `unordered_weighted_ranking`, `pool_independent_iff_exact` |
| `lem:score-range` | Uniform fitted score range | Proved | `score_range` |
| `lem:score-sensitivity` | Smoothness and derivative of the BT fit | Proved | `fit_smooth_implicit` constructs a smooth local extension and identifies its inverse-Hessian derivative. `fit_derivative_oscillation` proves the pointwise bound. |
| `lem:response-bounds` | Gibbs derivative and DPO mass floor | Proved | `gibbs_derivative_bounds`, `dpo_response_floor` |
| `prop:mixed-dpo` | Mixed-pool DPO win rates and exploitability | Proved | `dpo_fixed_exists`, `mixed_pool_win_gap`, `dpo_exploitability_bound` |
| `mthm:T3` | Balanced discrete stability | Proved | `balanced_discrete_stability` proves the exact equivalence for exponential stability and instability above threshold for both true updates on centered logits, including the exclusion of exponential stability at equality. |
| `mthm:T4b` | RLHF stability under weak feedback | Proved | `rlhf_weak_feedback` computes with the actual centered reward and logit derivatives, constructs global solutions and proves nonlinear local exponential decay for every positive reward speed. The hypothesis uses the equivalent Rayleigh and operator-norm bounds. |
| `mthm:T5b` | Higher-dimensional DPO history | Proved | `dpo_history_local_exponential` proves local exponential stability in logarithmic time for all admissible preferences. `dpo_strong_history` and `dpo_weak_history` prove global attraction in the two stated regimes. |
| `lem:T5c3-equilibrium` | DPO equilibrium and confinement | Proved | `dpo_on_policy_target`, `dpo_history_local_exponential`, and `dpo_history_existence_confinement` establish uniqueness, local exponential stability and compact interior confinement. |
| `cor:strong-averaging` | Strong regularization under history sampling | Proved | `dpo_strong_history` proves the stated temperature threshold and global convergence of the running pool and the instantaneous DPO response. |
| `lem:T5c3-coordinates` | Scalar residual and planar reward coordinates | Proved | `Planar.scalar_residual`, `Planar.exact_iff_logOdds`, `Planar.reward_coordinate_diffeomorphism`, and `Planar.reward_jacobian` cover the residual, sign, smooth inverse, partial derivatives, and positive determinant. |
| `lem:T5c3-divergence` | Planar divergence identity | Proved | `Planar.planar_flow_eq_dpo` identifies the vector field, `Planar.divergence_identity` computes its divergence, and `Planar.divergence_period` integrates it over a period. |
| `lem:T5c3-curl` | Strict curl sign | Proved | `Planar.reward_curl` identifies the actual partial derivatives and strict sign. `Planar.curl_form_pullback` proves the change-of-coordinates identity. |
| `lem:T5c3-orientation` | Orientation of a periodic orbit | Partial | `Planar.orientation_ray_crossing` proves the strict crossing direction on the entire equilibrium ray. `Planar.periodic_orbit_orientation` determines the interior side of the supporting tangent for every bounded open region bounded by the orbit. An explicit connection to the bounded component remains. |
| `lem:T5c3-multiplier` | Attraction of a hypothetical orbit | Partial | `Planar.section_return_derivative` computes the transverse derivative from a smooth solution family. Strict circulation and construction of an attracting first-return map remain. |
| `prop:finite-history` | Finite-speed RLHF inherits DPO history convergence | Partial | `history_reward_bound` proves a uniform bound for arbitrary time-varying sampling by an invariant reward polytope. `finite_history_tracking` proves inverse-time reward, logit, and policy tracking. `finite_history_global_from_start` constructs a global trajectory from every allowed initial condition and transfers global attraction of DPO to every finite-speed RLHF trajectory. The local asymptotic stability clause remains. |
| `prop:offline` | Fixed-pool damped updates | Proved | `offline_targets`, `fixed_pool_iterates`, `fixed_pool_convergence`, `fixed_pool_exponential` |
| `prop:full-step` | Contraction of full policy updates | Proved | `full_step_contraction`, `weak_full_step` |
| `cor:reward-targets` | Stationary RLHF and DPO policies coincide | Proved | `reward_targets` |
| `prop:reward-global` | RLHF with a fixed pool or exact BT preferences | Proved | `rlhf_reward_global` constructs global trajectories and proves convergence of rewards and logits from every centered start in both cases. `rlhf_common_fit_convergence` gives exponential decay. |
| `cor:mixed-window` | Mixing shrinks the instability window | Proved | `balanced_rlhf_derivative`, `balanced_mode_restriction`, and `mixed_mode_growth` derive the rescaled frequency and growth test from the mixed model. `mixed_window_nested` and `mixed_window_empty` prove nesting and the operator-norm cutoff. |
