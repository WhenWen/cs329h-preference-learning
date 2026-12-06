# Lean proofs of preference learning results

This package formalizes results from *Where Does Preference Learning Converge?* The source revision is `2ad634efd5ff45608939b3a09c37446213f499b7`. The report uses the link σ(4x), positive comparison weights and a full-support reference policy. All estimates below use the report’s win-rate units.

## Build

Run these commands from the repository root with Elan installed. The package pins Lean 4.30.0-rc1 and its dependency revisions.

```sh
cd lean
lake exe cache get
lake build
lake env lean Audit.lean
```

The audit checks transitive axiom dependencies for exported theorem declarations, including generated lemmas. It allows only `propext`, `Classical.choice`, and `Quot.sound`.

The root module `PreferenceLearning` imports the proofs. All declarations below are in the `PreferenceLearning` namespace. The compact-convex fixed-point argument uses [the fixed-point theorem library](https://github.com/harfe/fixed-point-theorems-lean4) and the remaining library results come from mathlib.

The [main-paper coverage table](COVERAGE.md) tracks every numbered result in the body and appendices.

## Checked results

| Manuscript claim | Lean declarations and scope |
| --- | --- |
| T1, weighted Bradley–Terry ranking | `unordered_weighted_ranking`, `weighted_ranking`, `fit_ranking`, `pool_independent_iff_exact`. The proof constructs the unique centered minimizer, differentiates the population loss, and proves strict ranking, ties, and the characterization of exact BT preferences. `pairLoss_crossEntropy` and `ordered_loss_identity` relate the two loss conventions. |
| Fitted score range | `score_range` bounds every pairwise difference uniformly in the positive pool, with the stated factor (n−1)/4. |
| T2(a,d), IPO targets and mixing | `ipo_fixed_point` proves existence and uniqueness at every mixing share. `regularized_gap` identifies the maximizing response and exact KL gap for all challengers, including those on the boundary. `nash_iff_response` characterizes equilibrium. `mixed_ipo_gap_bound` proves the quadratic upper bound for each challenger. `sharp_mixing_example` constructs a cyclic game and a full-support baseline for every prescribed reference and positive temperature in every dimension ≥3, and proves the matching lower bound uniformly in the mixing share. |
| T2(b), DPO targets | `dpo_fixed_exists`, `dpo_on_policy_target`, `mixed_pool_win_gap`, `dpo_exploitability_bound`, `dpo_limit`. These cover on-policy uniqueness, mixed-pool existence, both exploitability bounds and all vanishing-temperature limit points. |
| T2(c), weak-preference comparison | `weak_preference_comparison` proves uniqueness of both policies and an ℓ¹ distance bound of (4n⁴/τ)c³ for 0 ≤ c ≤ 1/2. This gives the cubic order with a different constant from the companion. |
| Fixed-pool updates | `response_formula`, `fixed_pool_iterates`, `fixed_pool_convergence`, `offline_targets`. These give the normalized policy, unique fixed logits and convergence from arbitrary finite logits for every allowed fixed step. |
| Damped on-policy updates | `on_policy_small_steps` proves local exponential stability for all sufficiently small step sizes under both algorithms. `damped_policy_logits` relates the update in policy coordinates to logit interpolation. |
| Full-step updates under mixed sampling | `full_step_contraction` proves uniqueness, global convergence and the geometric rate (1−ε)L under the stated ℓ¹ contraction criterion for either method. `weak_full_step` proves that sufficiently weak preferences meet the criterion uniformly over all references and mixing shares. |
| Response sensitivity | `response_derivative`, `response_l1_bound` and `fit_sensitivity` bound changes in the Gibbs policy and exact BT fit. `fit_smooth_implicit` and `fit_derivative_oscillation` prove smoothness, the inverse-Hessian derivative, and its pointwise oscillation bound. `dpo_high_temperature_lipschitz` and `dpo_weak_lipschitz` prove uniform contraction at sufficiently high temperature or sufficiently weak preferences. |
| Stationary RLHF and DPO policies | `reward_targets` eliminates the stationary reward and logits at any consistent sampling pool, including a stationary history pool. |
| Coupled RLHF convergence | `rlhf_reward_global` proves existence and convergence from every centered start for fixed pools and for on-policy or mixed sampling under exact BT preferences. `rlhf_reward_global_any_start` extends the result to arbitrary finite rewards and logits. `rlhf_common_fit_convergence` gives an exponential bound depending on the initial state. |
| T3, T4(b,c), stability calculations | `damped_mode_threshold`, `small_gain_coercivity`, `growing_mode_iff`, `decaying_modes_iff`, `neutral_mode_iff`, `instability_window_nonempty`. These check the scalar mode equation and Lyapunov inequality. `balanced_rlhf_derivative` computes the mixed RLHF Jacobian at the uniform point. `balanced_mode_restriction` identifies its two-dimensional block, and `mixed_window_empty` proves the paper’s cutoff in the Euclidean operator norm. `rlhf_weak_feedback` proves nonlinear exponential stability under the weak-feedback condition. `balanced_discrete_stability`, `balanced_rlhf_exponential`, and `balanced_rlhf_unstable` prove the nonlinear balanced thresholds for damped updates and the coupled RLHF flow. |
| T5(a), IPO history averaging | `history_gap_deriv` proves the exact dissipation identity in physical time. `ipo_history_convergence` proves the 1/(1+t) gap bound and convergence of both the pool and the instantaneous policy to the unique regularized Nash equilibrium for every global full-support solution of the history ODE. `ipo_history_wellposed` constructs the unique global full-support solution from every positive starting pool. `ipo_history_from_start` combines existence and convergence. |
| DPO history averaging | `dpo_history_existence_confinement` gives global existence and compact interior confinement. `dpo_equilibrium_linearization` proves skewness in the fitted Hessian metric, and `dpo_history_local_exponential` proves nonlinear local exponential stability in every dimension. `dpo_weak_history` and `dpo_strong_history` prove global convergence of both policies for weak preferences and for the exact strong-regularization threshold. |
| Finite-speed RLHF under history sampling | `finite_history_inherits_dpo` proves local asymptotic stability for each fixed starting clock, constructs trajectories, and proves convergence of the pool and policy from arbitrary finite rewards and logits whenever DPO converges globally. |
| Three-item planar dynamics | `Planar.reward_coordinate_diffeomorphism`, `Planar.reward_jacobian`, `Planar.divergence_identity`, `Planar.divergence_period`, and `Planar.reward_curl` prove the coordinate, divergence, and curl lemmas. `Planar.periodic_orbit_signed_area` determines orientation and `Planar.periodic_circulation_neg` proves strict negative circulation. `Planar.three_item_dpo_global` proves global convergence of the pool and the instantaneous DPO policy in physical time. `Planar.dpo_periodic_multiplier_attraction` proves the first-return multiplier bound and attraction of an open neighborhood of a hypothetical orbit. |

## Three-item convergence proof

For exact Bradley–Terry preferences, the fitted response is constant and the history trajectory has an explicit solution. For general three-item preferences the Lean proof uses the first two pool masses $x,y$ and the coordinates $r=x+y$ and $c=y/r$. Every trajectory stays inside a compact rectangle in these coordinates. The Lyapunov function in `Planar.exists_rectangular_lyapunov` decreases strictly whenever the angular velocity is nonzero. By `dpo_history_lasalle`, every accumulation point starts a forward trajectory with constant energy. Its angle stays fixed, and strict radial monotonicity of the angular signal fixes its radius. The unique stationary policy is therefore the limit.

The three-item convergence proof covers every admissible preference matrix. In four or more items, the paper proves the stated weak-preference and strong-regularization regimes and leaves unrestricted global convergence open.
