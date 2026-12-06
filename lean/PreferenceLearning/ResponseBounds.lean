import PreferenceLearning.FullStep

namespace PreferenceLearning
open Finset

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Fréchet derivative of the Gibbs map, its ℓ¹ oscillation bound, and the
corresponding bound by twice the supremum norm. -/
theorem gibbs_derivative_bounds (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) (s : ι → ℝ) :
    let Q := fun u => (response ρ τ u).mass
    HasFDerivAt Q (fderiv ℝ Q s) s ∧ ∀ v : ι → ℝ,
      (∀ i, fderiv ℝ Q s v i = Q s i*((v i-∑ j, Q s j*v j)/τ)) ∧
      (∀ D : ℝ, (∀ i j, |v i-v j| ≤ D) → (∑ i, |fderiv ℝ Q s v i|) ≤ D/τ) ∧
      (∑ i, |fderiv ℝ Q s v i|) ≤ 2*‖v‖/τ := by
  intro Q
  have hd : Differentiable ℝ Q := by
    have hc : ContDiff ℝ 1 Q := by
      unfold Q response softmax
      fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
    exact hc.differentiable (by norm_num)
  refine ⟨(hd s).hasFDerivAt,fun v => ?_⟩
  have curve : HasDerivAt (fun t : ℝ => s+t • v) v 0 := by
    simpa using (((hasDerivAt_id (0:ℝ)).smul_const v).const_add s)
  have hd0 : HasFDerivAt Q (fderiv ℝ Q s) ((fun t : ℝ => s+t • v) 0) := by simpa using (hd s).hasFDerivAt
  have dQ := hd0.comp_hasDerivAt (0:ℝ) curve
  have coord i : fderiv ℝ Q s v i = Q s i*((v i-∑ j, Q s j*v j)/τ) := by
    have hr := response_derivative ρ τ s v 0 i
    exact (hasDerivAt_pi.mp dQ i).unique (by simpa [Q,Function.comp_def] using hr)
  have bound (D : ℝ) (hv : ∀ i j, |v i-v j| ≤ D) : (∑ i, |fderiv ℝ Q s v i|) ≤ D/τ := by
    have mean i : |v i-∑ j, Q s j*v j| ≤ D := by
      have eqn : v i-∑ j, Q s j*v j = ∑ j, Q s j*(v i-v j) := by
        simp [mul_sub,sum_sub_distrib,← sum_mul,Q,(response ρ τ s).total]
      rw [eqn]
      apply (abs_sum_le_sum_abs _ _).trans
      calc
        _ ≤ ∑ j, Q s j*D := sum_le_sum fun j _ => by
          rw [abs_mul,abs_of_pos ((response _ _ _).positive j)]
          exact mul_le_mul_of_nonneg_left (hv i j) ((response _ _ _).positive j).le
        _ = D := by rw [← sum_mul,show ∑ j, Q s j = 1 from (response ..).total,one_mul]
    calc
      _ ≤ ∑ i, Q s i*(D/τ) := sum_le_sum fun i _ => by
        rw [coord,abs_mul,abs_div,abs_of_pos hτ,abs_of_pos ((response _ _ _).positive i)]
        exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (mean i) hτ.le) ((response _ _ _).positive i).le
      _ = _ := by rw [← sum_mul,show ∑ j, Q s j = 1 from (response ..).total,one_mul]
  refine ⟨coord,bound,bound _ (fun i j => ?_)⟩
  apply (abs_sub ..).trans
  have h (k) : |v k| ≤ ‖v‖ := norm_le_pi_norm v k
  linarith [h i,h j]

/-- Uniform coordinate floor of the DPO response at the exact score-range constant. -/
theorem dpo_response_floor {P : ι → ι → ℝ} (hP : Admissible P) (ρ μ : Pool ι)
    {τ δ : ℝ} (hτ : 0 < τ) (hδ : 0 < δ) (hl : ∀ i j, δ ≤ P i j) (i : ι) :
    let R := (Fintype.card ι-1 : ℝ)/4 * Real.log ((1-δ)/δ)
    ρ.mass i*Real.exp (-R/τ) ≤ (dpoResponse P hP ρ τ μ).mass i := by
  intro R
  let r := (weighted_ranking P hP μ).exists.choose
  have hr : IsFit P μ r := (weighted_ranking P hP μ).exists.choose_spec.2.2.1
  have hh j : r j/τ ≤ (r i+R)/τ := by
    apply div_le_div_of_nonneg_right _ hτ.le
    linarith [show r j-r i ≤ R from score_range hP hr hδ hl j i]
  have Zpos : 0 < ∑ j, ρ.mass j*Real.exp (r j/τ) := sum_pos
    (fun j _ => mul_pos (ρ.positive j) (Real.exp_pos _)) univ_nonempty
  have Zle : (∑ j, ρ.mass j*Real.exp (r j/τ)) ≤ Real.exp ((r i+R)/τ) := calc
    _ ≤ ∑ j, ρ.mass j*Real.exp ((r i+R)/τ) := sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hh j)) (ρ.positive j).le
    _ = _ := by rw [← sum_mul,ρ.total,one_mul]
  have formula := response_formula ρ τ r i
  rw [targetLogits,softmax_center] at formula
  change _ ≤ (response ρ τ r).mass i
  rw [show (response ρ τ r).mass i = _ from formula,le_div_iff₀ Zpos]
  calc
    _ ≤ ρ.mass i*Real.exp (-R/τ)*Real.exp ((r i+R)/τ) :=
      mul_le_mul_of_nonneg_left Zle (mul_pos (ρ.positive _) (Real.exp_pos _)).le
    _ = _ := by rw [mul_assoc,← Real.exp_add]; congr 2; ring

end PreferenceLearning
