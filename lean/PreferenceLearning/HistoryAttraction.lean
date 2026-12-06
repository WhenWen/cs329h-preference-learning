import PreferenceLearning.HistoryTracking
import PreferenceLearning.DpoLocalStability

namespace PreferenceLearning

open Finset Set Filter Metric
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

private noncomputable def dpoDrift {P : ι → ι → ℝ} (hP : Admissible P) (ρ : Pool ι) (τ : ℝ)
    (q : Pool ι) : ι → ℝ := (dpoResponse P hP ρ τ q).mass-q.mass

private theorem drift_lipschitz {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) :
    ∃ K > 0, ∀ p q : Pool ι, ‖dpoDrift hP ρ τ p-dpoDrift hP ρ τ q‖ ≤ K*‖p.mass-q.mass‖ := by
  obtain ⟨k,hk,lip⟩ := dpo_high_temperature_lipschitz P hP
  let n : ℝ := Fintype.card ι
  refine ⟨k/τ*n+1,by dsimp [n]; positivity,fun p q => ?_⟩
  let Q := dpoResponse P hP ρ τ
  have fit (z : Pool ι) : IsFit P z (historyFit hP z) :=
    (weighted_ranking P hP z).exists.choose_spec.2.2.1
  have diff := lip ρ p q _ _ (fit p) (fit q) τ hτ
  have d : l1dist (Q p).mass (Q q).mass ≤ k/τ*l1dist p.mass q.mass := by
    simpa only [Q,dpo_response_eq_fit hP ρ p τ (fit p),dpo_response_eq_fit hP ρ q τ (fit q)] using diff
  have upper : l1dist p.mass q.mass ≤ n*‖p.mass-q.mass‖ := calc
    _ ≤ ∑ i : ι, ‖p.mass-q.mass‖ := sum_le_sum fun i _ => norm_le_pi_norm (p.mass-q.mass) i
    _ = _ := by simp [n,nsmul_eq_mul]
  have op : ‖(Q p).mass-(Q q).mass‖ ≤ l1dist (Q p).mass (Q q).mass :=
    (pi_norm_le_iff_of_nonneg (sum_nonneg fun i _ => abs_nonneg _)).mpr fun i =>
      single_le_sum (fun j _ => abs_nonneg ((Q p).mass j-(Q q).mass j)) (mem_univ i)
  have eqn : dpoDrift hP ρ τ p-dpoDrift hP ρ τ q = ((Q p).mass-(Q q).mass)-(p.mass-q.mass) := by
    dsimp [dpoDrift,Q]; abel
  rw [eqn]
  exact (norm_sub_le ..).trans (by nlinarith only [op,d,mul_le_mul_of_nonneg_left upper (div_pos hk hτ).le])

/-- Finite-time comparison for an exact history and a history perturbed by
a bounded forcing, allowing their starting pools to differ. -/
private theorem compare_history {P : ι → ι → ℝ} {hP : Admissible P} {ρ : Pool ι} {τ K : ℝ}
    (lip : ∀ p q : Pool ι, ‖dpoDrift hP ρ τ p-dpoDrift hP ρ τ q‖ ≤ K*‖p.mass-q.mass‖)
    (γ η : ℝ → Pool ι) (e : ℝ → ι → ℝ) {T ε : ℝ} (hT : 0 ≤ T)
    (hd : ∀ t ≥ 0, HasDerivAt (fun u => (γ u).mass) (dpoDrift hP ρ τ (γ t)+e t) t)
    (he : ∀ t ≥ 0, ‖e t‖ ≤ ε) (hη : IsDpoHistory P hP ρ τ η) :
    ‖(γ T).mass-(η T).mass‖ ≤ gronwallBound ‖(γ 0).mass-(η 0).mass‖ K ε T := by
  let d := fun t => (γ t).mass-(η t).mass
  let v := fun t => (dpoDrift hP ρ τ (γ t)+e t)-dpoDrift hP ρ τ (η t)
  have dd t (ht : 0 ≤ t) : HasDerivAt d (v t) t := (hd t ht).sub (hη t ht)
  have h := norm_le_gronwallBound_of_norm_deriv_right_le (f := d) (f' := v)
    (a := 0) (b := T) (δ := ‖d 0‖) (K := K) (ε := ε)
    (fun t ht => (dd t ht.1).continuousAt.continuousWithinAt)
    (fun t ht => (dd t ht.1).hasDerivWithinAt) le_rfl (fun t ht => by
      have eqn : v t=(dpoDrift hP ρ τ (γ t)-dpoDrift hP ρ τ (η t))+e t := by dsimp [v]; abel
      rw [eqn]
      exact (norm_add_le ..).trans (add_le_add (lip _ _) (he t ht.1))) T ⟨hT,le_rfl⟩
  simpa [d] using h

private theorem history_shift {P : ι → ι → ℝ} {hP : Admissible P} {ρ : Pool ι} {τ : ℝ}
    {γ : ℝ → Pool ι} (hd : IsDpoHistory P hP ρ τ γ) {s : ℝ} (hs : 0 ≤ s) :
    IsDpoHistory P hP ρ τ (fun t => γ (s+t)) := by
  intro t ht
  have h := (hd (s+t) (add_nonneg hs ht)).scomp t ((hasDerivAt_id t).const_add s)
  simpa only [Function.comp_def,one_mul,mul_one,smul_eq_mul,one_smul] using h

private theorem dpo_stays_close {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ z : Pool ι) {τ : ℝ} (hτ : 0 < τ) (hz : IsDpoFixed P ρ τ z z) {ε : ℝ} (hε : 0 < ε) :
    ∃ η > 0, ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → ‖(γ 0).mass-z.mass‖ < η →
      ∀ t ≥ 0, ‖(γ t).mass-z.mass‖ < ε := by
  obtain ⟨r,a,b,δ,ha,hb,hδ,norms,dec⟩ := dpo_history_local_exponential hP ρ z hτ hz
  refine ⟨min δ (a*ε/b),lt_min hδ (div_pos (mul_pos ha hε) hb),fun γ hd near t ht => ?_⟩
  have h := dec γ hd (near.trans_le (min_le_left ..)) t ht
  let L := hessianCoordinates z r
  have ht' : Real.exp (-t) ≤ 1 := by simpa using (Real.exp_le_exp.mpr (neg_nonpos.mpr ht))
  have hdec : ‖L ((γ t).mass-z.mass)‖ ≤ ‖L ((γ 0).mass-z.mass)‖ := by
    have := mul_le_mul_of_nonneg_right ht' (sq_nonneg ‖L ((γ 0).mass-z.mass)‖)
    nlinarith [norm_nonneg (L ((γ 0).mass-z.mass))]
  have init := (lt_div_iff₀ hb).mp (near.trans_le (min_le_right ..))
  have lt : a*‖(γ t).mass-z.mass‖ < a*ε := by linarith [(norms ((γ t).mass-z.mass)).1,
    (norms ((γ 0).mass-z.mass)).2]
  exact lt_of_mul_lt_mul_left lt ha.le

/-- Global DPO attraction is uniform over any compact set of interior initial pools.
The common time also controls every later time. -/
theorem uniform_dpo_attraction {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ z : Pool ι) {τ : ℝ} (hτ : 0 < τ) (hz : IsDpoFixed P ρ τ z z)
    (attract : ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass))
    (K : Set (ι → ℝ)) (compact : IsCompact K) (inside : ∀ u ∈ K, ∃ q : Pool ι,q.mass=u) :
    ∀ ε > 0, ∃ T ≥ 0, ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → (γ 0).mass ∈ K →
      ∀ t ≥ T, ‖(γ t).mass-z.mass‖ < ε := by
  classical
  intro ε hε
  obtain ⟨η,hη,stay⟩ := dpo_stays_close hP ρ z hτ hz hε
  obtain ⟨k,hk,lip⟩ := drift_lipschitz hP ρ hτ
  have enter (u : K) : ∃ s ≥ 0, ∃ b > 0, ∀ γ : ℝ → Pool ι,
      IsDpoHistory P hP ρ τ γ → (γ 0).mass ∈ ball u.val b → ∀ t ≥ s, ‖(γ t).mass-z.mass‖ < ε := by
    obtain ⟨q,hq⟩ := inside u u.property
    obtain ⟨y,hy0,hy⟩ := (dpo_history_existence_confinement P hP ρ q hτ).1
    have ev := (attract y hy).eventually (ball_mem_nhds z.mass (half_pos hη))
    obtain ⟨s,hs,hit⟩ := (ev.and (eventually_ge_atTop 0)).exists
    have hclose : ‖(y s).mass-z.mass‖ < η/2 := by simpa [mem_ball,dist_eq_norm] using hs
    let b := η/2/Real.exp (k*s)
    refine ⟨s,hit,b,by dsimp [b]; positivity,fun γ hd hγ t ht => ?_⟩
    have c := compare_history lip γ y (fun _ => 0) hit
      (fun t ht => by simpa only [add_zero] using hd t ht)
      (ε := 0) (fun _ _ => by simp) hy
    rw [gronwallBound_ε0,hy0,hq] at c
    have init : ‖(γ 0).mass-u.val‖ < b := by simpa only [mem_ball,dist_eq_norm] using hγ
    have close : ‖(γ s).mass-z.mass‖ < η := by
      have := norm_sub_le_norm_sub_add_norm_sub (γ s).mass (y s).mass z.mass
      linarith [(lt_div_iff₀ (Real.exp_pos _)).mp init]
    have shift := stay (fun v => γ (s+v)) (history_shift hd hit) (by simpa using close) (t-s) (sub_nonneg.mpr ht)
    simpa using shift
  choose s hs b hb hh using enter
  obtain ⟨S,cover⟩ := compact.elim_finite_subcover (fun u : K => ball u.val (b u)) (fun _ => isOpen_ball)
    (fun u hu => mem_iUnion.mpr ⟨⟨u,hu⟩,mem_ball_self (hb _)⟩)
  refine ⟨∑ u ∈ S,s u,sum_nonneg fun u _ => hs u,fun γ hd hinit t ht => ?_⟩
  obtain ⟨u,hu,near⟩ := mem_iUnion₂.mp (cover hinit)
  exact hh u γ hd near t ((single_le_sum (fun j _ => hs j) hu).trans ht)


/-- A precompact interior DPO history perturbed by exponentially decaying forcing
in logarithmic time converges to the globally attracting fixed point. -/
private theorem perturbed_dpo_attraction {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ z : Pool ι) {τ : ℝ} (hτ : 0 < τ) (hz : IsDpoFixed P ρ τ z z)
    (attract : ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass))
    (γ : ℝ → Pool ι) (e : ℝ → ι → ℝ) {C b : ℝ} (hC : 0 ≤ C) (hb : 0 < b)
    (floor : ∀ t ≥ 0, ∀ i,b ≤ (γ t).mass i) (err : ∀ t ≥ 0, ‖e t‖ ≤ C*Real.exp (-t))
    (hd : ∀ t ≥ 0, HasDerivAt (fun u => (γ u).mass) (dpoDrift hP ρ τ (γ t)+e t) t) :
    Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass) := by
  let K := stdSimplex ℝ ι ∩ Ici (fun _ : ι => b)
  have compact : IsCompact K := (isCompact_stdSimplex ℝ ι).inter_right isClosed_Ici
  have inside (u) (hu : u ∈ K) : ∃ q : Pool ι,q.mass=u := ⟨⟨u,fun i => hb.trans_le (hu.2 i),hu.1.2⟩,rfl⟩
  have mem t (ht : 0 ≤ t) : (γ t).mass ∈ K := ⟨⟨fun i => ((γ t).positive i).le,(γ t).total⟩,floor t ht⟩
  obtain ⟨k,hk,lip⟩ := drift_lipschitz hP ρ hτ
  apply Metric.tendsto_atTop.mpr
  intro ε hε
  obtain ⟨T,hT,uniform⟩ := uniform_dpo_attraction hP ρ z hτ hz attract K compact inside (ε/2) (half_pos hε)
  have small : Tendsto (fun s => gronwallBound 0 k (C*Real.exp (-s)) T) atTop (𝓝 0) := by
    have he := Real.tendsto_exp_neg_atTop_nhds_zero.const_mul C
    have lim := (gronwallBound_continuous_ε 0 k T).continuousAt.tendsto.comp he
    simpa [Function.comp_def,gronwallBound_ε0_δ0] using lim
  obtain ⟨S,hS⟩ := eventually_atTop.mp (small.eventually (gt_mem_nhds (half_pos hε)))
  refine ⟨max S 0+T,fun t ht => ?_⟩
  let s := t-T
  have hs : 0 ≤ s := by dsimp [s]; linarith [le_max_right S 0]
  have late : S ≤ s := by dsimp [s]; linarith [le_max_left S 0]
  obtain ⟨y,hy0,hy⟩ := (dpo_history_existence_confinement P hP ρ (γ s) hτ).1
  have near := uniform y hy (by rw [hy0]; exact mem s hs) T le_rfl
  have dshift u (hu : 0 ≤ u) := (hd (s+u) (add_nonneg hs hu)).scomp u ((hasDerivAt_id u).const_add s)
  have diff := compare_history lip (fun u => γ (s+u)) y (fun u => e (s+u)) hT
    (fun u hu => by simpa only [Function.comp_def,one_smul] using dshift u hu)
    (fun u hu => (err _ (add_nonneg hs hu)).trans (mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr (by linarith : -(s+u) ≤ -s)) hC)) hy
  simp only [add_zero,hy0,sub_self,norm_zero,show s+T=t by dsimp [s]; ring] at diff
  rw [dist_eq_norm]
  linarith [norm_sub_le_norm_sub_add_norm_sub (γ t).mass (y T).mass z.mass,hS s late]

/-- Once the mean converges to a fixed policy, tracking and continuity of the
centered fit give convergence of the reward, logits, and current policy. -/
theorem finite_history_limits_of_mean_with_mass {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z)
    (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ) (m : ℝ) (hm : 1 ≤ m) (traj : IsRlhfHistory P ρ τ α μ r x m)
    (hc₀ : ∑ i,r 0 i=0) (μlim : Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass)) :
    Tendsto r atTop (𝓝 (historyFit hP z)) ∧
    Tendsto x atTop (𝓝 (targetLogits ρ τ (historyFit hP z))) ∧
    Tendsto (fun t => (softmax (x t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨C,hC,tracking⟩ := finite_history_tracking_with_mass hP ρ hτ hα μ r x m hm traj hc₀
  have spec (q : Pool ι) : (∑ i,historyFit hP q i)=0 ∧ IsFit P q (historyFit hP q) :=
    ⟨(weighted_ranking P hP q).exists.choose_spec.1,(weighted_ranking P hP q).exists.choose_spec.2.2.1⟩
  obtain ⟨g,hg,hgz,agree,_⟩ := fit_smooth_implicit hP z _ (spec z).2 (spec z).1
  have slim : Tendsto (fun t => historyFit hP (μ t)) atTop (𝓝 (historyFit hP z)) := by
    rw [← hgz]
    apply (hg.continuousAt.tendsto.comp μlim).congr'
    filter_upwards [μlim.eventually agree] with t ht
    exact centered_fit_unique (ht.2 _ rfl) (spec _).2 ht.1 (spec _).1
  have tgt : Continuous (targetLogits ρ τ) := by unfold targetLogits center; fun_prop
  have targetlim := (tgt.continuousAt (x := historyFit hP z)).tendsto.comp slim
  have decay : Tendsto (fun t : ℝ => C/(1+t)) atTop (𝓝 0) := by
    simpa [div_eq_mul_inv] using (tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)).const_mul C
  have transfer (a g : ℝ → ι → ℝ) (l : ι → ℝ) (hg : Tendsto g atTop (𝓝 l))
      (bd : ∀ t ≥ 0, ‖a t-g t‖ ≤ C/(1+t)) : Tendsto a atTop (𝓝 l) := by
    have hn := squeeze_zero' (.of_forall fun t => norm_nonneg (a t-g t))
      ((eventually_ge_atTop 0).mono fun t ht => bd t ht) decay
    have h := (tendsto_zero_iff_norm_tendsto_zero.mpr hn).add hg
    simpa using h
  have xlim := transfer x _ _ targetlim (fun t ht => (tracking t ht).2.1)
  have sm : Continuous (fun w : ι → ℝ => (softmax w).mass) := by
    unfold softmax; fun_prop (disch := intro w; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  refine ⟨transfer r _ _ slim (fun t ht => (tracking t ht).1),xlim,?_⟩
  have hit := sm.continuousAt.tendsto.comp xlim
  obtain ⟨s,hs,hz⟩ := hz
  have target : (softmax (targetLogits ρ τ (historyFit hP z))).mass=z.mass := by
    rw [targetLogits,softmax_center]
    change (response ρ τ _).mass=_
    rw [← dpo_response_eq_fit hP ρ z τ (spec z).2,dpo_response_eq_fit hP ρ z τ hs,hz]
  simpa only [Function.comp_def,target] using hit

theorem finite_history_limits_of_mean {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z)
    (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ) (traj : IsRlhfHistory P ρ τ α μ r x)
    (hc₀ : ∑ i,r 0 i=0) (μlim : Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass)) :
    Tendsto r atTop (𝓝 (historyFit hP z)) ∧
    Tendsto x atTop (𝓝 (targetLogits ρ τ (historyFit hP z))) ∧
    Tendsto (fun t => (softmax (x t)).mass) atTop (𝓝 z.mass) := by
  exact finite_history_limits_of_mean_with_mass hP ρ z hτ hα hz μ r x 1 le_rfl traj hc₀ μlim

/-- Conditional global attraction in the finite-update-speed history proposition.
Every physical-time RLHF history tends to the DPO fixed policy whenever the exact
DPO histories do. The history, reward, logits and current policy all converge. -/
theorem finite_history_global_convergence {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z)
    (attract : ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass))
    (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ) (traj : IsRlhfHistory P ρ τ α μ r x)
    (hc₀ : ∑ i,r 0 i=0) :
    Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass) ∧
    Tendsto r atTop (𝓝 (historyFit hP z)) ∧
    Tendsto x atTop (𝓝 (targetLogits ρ τ (historyFit hP z))) ∧
    Tendsto (fun t => (softmax (x t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨C,hC,tracking⟩ := finite_history_tracking hP ρ hτ hα μ r x traj hc₀
  obtain ⟨_,_,b,_,_,hb,conf⟩ := finite_history_confinement P hP ρ hα μ r x traj hc₀
  let time := fun u : ℝ => Real.exp u-1
  let γ := fun u => μ (time u)
  let e := fun u => (softmax (x (time u))).mass-(dpoResponse P hP ρ τ (γ u)).mass
  have pos u (hu : 0 ≤ u) : 0 ≤ time u := sub_nonneg.mpr (Real.one_le_exp hu)
  have lim := perturbed_dpo_attraction hP ρ z hτ hz attract γ e hC hb
    (fun u hu i => ((conf _ (pos u hu)).2.2 i).2) (fun u hu => by
      have tr := (tracking (time u) (pos u hu)).2.2
      simpa [e,γ,time,Real.exp_neg,div_eq_mul_inv] using tr) (by
      intro u hu
      apply hasDerivAt_pi.mpr
      intro i
      have dh := ((traj (time u) (pos u hu) i).2.2).comp u ((Real.hasDerivAt_exp u).sub_const 1)
      convert dh using 1
      dsimp [time,e,γ,dpoDrift]
      rw [show 1+(Real.exp u-1)=Real.exp u by ring]
      field_simp; ring)
  have lt : Tendsto (fun t : ℝ => Real.log (1+t)) atTop atTop :=
    Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ _ tendsto_id)
  have μlim : Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass) := (lim.comp lt).congr'
    ((eventually_ge_atTop (0:ℝ)).mono fun t ht => by
      simp only [Function.comp_apply,γ,time,Real.exp_log (show 0 < 1+t by linarith),add_sub_cancel_left])
  exact ⟨μlim,finite_history_limits_of_mean hP ρ z hτ hα hz μ r x traj hc₀ μlim⟩


/-- Uniform finite-time dependence of DPO history on its initial condition.
The first solution may be restarted at any nonnegative time. -/
theorem dpo_history_restart_bound {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) :
    ∃ k > 0, ∀ γ η : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → IsDpoHistory P hP ρ τ η →
      ∀ s ≥ 0, ∀ t ≥ 0,
      ‖(γ (s+t)).mass-(η t).mass‖ ≤ ‖(γ s).mass-(η 0).mass‖ * Real.exp (k*t) := by
  obtain ⟨k,hk,lip⟩ := drift_lipschitz hP ρ hτ
  refine ⟨k,hk,fun γ η hγ hη s hs t ht => ?_⟩
  have h := compare_history lip (fun u => γ (s+u)) η (fun _ => 0) ht
    (fun u hu => by simpa only [add_zero] using history_shift hγ hs u hu)
    (ε := 0) (fun _ _ => by simp) hη
  simpa only [gronwallBound_ε0,add_zero] using h

end PreferenceLearning
