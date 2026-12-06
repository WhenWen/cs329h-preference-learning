import PreferenceLearning.DpoHistory

namespace PreferenceLearning

open Filter Set
open scoped Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- For Bradley–Terry comparisons the history equation has an explicit solution
in logarithmic time, at every temperature and for every finite item set. -/
theorem bradley_terry_history (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    (s : ι → ℝ) (hBT : ∀ i j, link (s i-s j) = P i j) {τ : ℝ} (hτ : 0 < τ) :
    let q := response ρ τ s
    (∀ μ, dpoResponse P hP ρ τ μ = q) ∧ IsDpoFixed P ρ τ q q ∧
    (∀ p₀ : Pool ι, ∃ p, p 0 = p₀ ∧ IsDpoHistory P hP ρ τ p) ∧
    ∀ p, IsDpoHistory P hP ρ τ p →
      (∀ t ≥ 0, ∀ i, (p t).mass i = q.mass i + Real.exp (-t)*((p 0).mass i-q.mass i)) ∧
      Tendsto (fun t => (p t).mass) atTop (𝓝 q.mass) ∧
      Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 q.mass) := by
  intro q
  have fit (μ : Pool ι) : IsFit P μ s := by simp [IsFit,hBT,win]
  have response_const μ : dpoResponse P hP ρ τ μ=q := dpo_response_eq_fit hP ρ μ τ (fit μ)
  refine ⟨response_const, ⟨s,fit q,rfl⟩,
    fun p₀ => (dpo_history_existence_confinement P hP ρ p₀ hτ).1, ?_⟩
  intro p hp
  have explicitSol (t : ℝ) (ht : 0 ≤ t) (i : ι) :
      (p t).mass i = q.mass i + Real.exp (-t)*((p 0).mass i-q.mass i) := by
    let g := fun u => Real.exp u * ((p u).mass i-q.mass i)
    have dg (u : ℝ) (hu : 0 ≤ u) : HasDerivAt g 0 u := by
      have d := hasDerivAt_pi.mp (hp u hu) i
      rw [response_const] at d
      convert (Real.hasDerivAt_exp u).mul (d.sub_const (q.mass i)) using 1
      change 0 = Real.exp u * ((p u).mass i-q.mass i) + Real.exp u*(q.mass i-(p u).mass i)
      ring
    have h := constant_of_has_deriv_right_zero (a := 0) (b := t)
      (fun u hu => (dg u hu.1).continuousAt.continuousWithinAt)
      (fun u hu => (dg u hu.1).hasDerivWithinAt) t ⟨ht, le_rfl⟩
    change Real.exp t *((p t).mass i-q.mass i) = Real.exp 0*((p 0).mass i-q.mass i) at h
    rw [Real.exp_zero,one_mul] at h
    rw [← h, ← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul]
    ring
  refine ⟨explicitSol, tendsto_pi_nhds.mpr (fun i => ?_), ?_⟩
  · have decay : Tendsto (fun t : ℝ => Real.exp (-t)) atTop (𝓝 0) :=
      Real.tendsto_exp_atBot.comp tendsto_neg_atTop_atBot
    have lim := (tendsto_const_nhds (x := q.mass i)).add
      (decay.mul_const ((p 0).mass i - q.mass i))
    apply (show Tendsto _ atTop (𝓝 (q.mass i)) by simpa using lim).congr'
    filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht using (explicitSol t ht i).symm
  · simp only [response_const]
    exact tendsto_const_nhds

/-- A return to the initial pool at a positive time is possible under
Bradley–Terry preferences only for a stationary history trajectory. -/
theorem bradley_terry_no_nonconstant_return (P : ι → ι → ℝ) (hP : Admissible P)
    (ρ : Pool ι) (s : ι → ℝ) (hBT : ∀ i j, link (s i-s j)=P i j) {τ : ℝ} (hτ : 0 < τ)
    (p : ℝ → Pool ι) (hp : IsDpoHistory P hP ρ τ p) {T : ℝ} (hT : 0 < T) (hret : p T=p 0) :
    ∀ t ≥ 0, p t=response ρ τ s := by
  have sol := ((bradley_terry_history P hP ρ s hBT hτ).2.2.2 p hp).1
  have initial i : (p 0).mass i=(response ρ τ s).mass i := by
    have h := sol T hT.le i
    rw [hret] at h
    have factor : (1-Real.exp (-T))*((p 0).mass i-(response ρ τ s).mass i)=0 := by linarith
    exact sub_eq_zero.mp ((mul_eq_zero.mp factor).resolve_left
      (sub_pos.mpr (Real.exp_lt_one_iff.mpr (neg_neg_of_pos hT))).ne')
  intro t ht
  apply Pool.ext
  funext i
  simpa [initial] using sol t ht i

end PreferenceLearning
