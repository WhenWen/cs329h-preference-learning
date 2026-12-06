import PreferenceLearning.DpoHistory

namespace PreferenceLearning

open Filter Set Finset
open scoped Topology ContDiff

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The original running average gives the initial pool unit mass and adds one
new observation per unit of physical time. -/
def IsPhysicalDpoHistory (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    (τ : ℝ) (p : ℝ → Pool ι) : Prop :=
  ∀ t ≥ 0, ∀ i, HasDerivAt (fun s => (p s).mass i)
    (((dpoResponse P hP ρ τ (p t)).mass i-(p t).mass i)/(1+t)) t

theorem physical_dpo_of_history {P : ι → ι → ℝ} {hP : Admissible P} {ρ : Pool ι} {τ : ℝ}
    {p : ℝ → Pool ι} (h : IsDpoHistory P hP ρ τ p) :
    IsPhysicalDpoHistory P hP ρ τ (fun t => p (Real.log (1+t))) := by
  intro t ht i
  have ht' : 1 ≤ 1+t := by linarith
  have d := (hasDerivAt_pi.mp (h _ (Real.log_nonneg ht')) i).comp t
    (((hasDerivAt_id t).const_add 1).log (by linarith : (1:ℝ)+t ≠ 0))
  simpa [Function.comp_def,div_eq_mul_inv,mul_comm] using d

theorem history_of_physical_dpo {P : ι → ι → ℝ} {hP : Admissible P} {ρ : Pool ι} {τ : ℝ}
    {p : ℝ → Pool ι} (h : IsPhysicalDpoHistory P hP ρ τ p) :
    IsDpoHistory P hP ρ τ (fun s => p (Real.exp s-1)) := by
  intro s hs
  apply hasDerivAt_pi.mpr
  intro i
  have d := (h _ (sub_nonneg.mpr (Real.one_le_exp hs)) i).comp s
    ((Real.hasDerivAt_exp s).sub_const 1)
  simpa [Function.comp_def,show 1+(Real.exp s-1) = Real.exp s by ring,(Real.exp_pos s).ne'] using d

/-- Convergence of the sampling pool to a fixed point implies convergence of
the instantaneous DPO policy to that same point. -/
theorem dpo_policy_of_pool_limit {P : ι → ι → ℝ} (hP : Admissible P) (ρ : Pool ι)
    {τ : ℝ} {z : Pool ι} (hz : IsDpoFixed P ρ τ z z)
    {p : ℝ → Pool ι} (lim : Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass)) :
    Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨r,⟨centered,_,fit,_⟩,_⟩ := weighted_ranking P hP z
  obtain ⟨g,hg,hgz,agree,_⟩ := fit_smooth_implicit hP z r fit centered
  have sm : Continuous (fun w : ι → ℝ => (response ρ τ w).mass) := by
    unfold response softmax
    fun_prop (disch := intro w; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  obtain ⟨s,hs,fix⟩ := hz
  have eqn : (response ρ τ r).mass=z.mass := by
    rw [← dpo_response_eq_fit hP ρ z τ fit,dpo_response_eq_fit hP ρ z τ hs,fix]
  have h := (sm.continuousAt.tendsto.comp hg.continuousAt.tendsto).comp lim
  rw [hgz,eqn] at h
  apply h.congr'
  filter_upwards [lim.eventually agree] with t ht
  exact congrArg Pool.mass (dpo_response_eq_fit hP ρ (p t) τ (ht.2 _ rfl)).symm

/-- Transfer a global attraction theorem back to the original physical clock,
including existence from each full-support initial pool. -/
theorem physical_dpo_global {P : ι → ι → ℝ} (hP : Admissible P) (ρ p₀ z : Pool ι)
    {τ : ℝ} (hτ : 0<τ) (hz : IsDpoFixed P ρ τ z z)
    (attract : ∀ p, IsDpoHistory P hP ρ τ p → Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass)) :
    (∃ p, p 0=p₀ ∧ IsPhysicalDpoHistory P hP ρ τ p) ∧
      ∀ p, IsPhysicalDpoHistory P hP ρ τ p →
        Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) ∧
        Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨x,hx,hd⟩ := (dpo_history_existence_confinement P hP ρ p₀ hτ).1
  refine ⟨⟨_,?_,physical_dpo_of_history hd⟩,fun p hp => ?_⟩
  · simpa using hx
  · have loglim : Tendsto (fun t : ℝ => Real.log (1+t)) atTop atTop :=
      Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)
    have pool := (attract _ (history_of_physical_dpo hp)).comp loglim
    have hp' : Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) := pool.congr' (by
      filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht
      simp [Real.exp_log (by linarith : 0<1+t)])
    exact ⟨hp',dpo_policy_of_pool_limit hP ρ hz hp'⟩

end PreferenceLearning
