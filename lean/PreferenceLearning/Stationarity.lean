import PreferenceLearning.DPO

namespace PreferenceLearning
open Finset

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Gradient of the unordered loss in the manuscript's win-rate units. -/
noncomputable def rewardGradient (P : ι → ι → ℝ) (μ : Pool ι) (r : ι → ℝ) (i : ι) :=
  4*μ.mass i*(∑ j, μ.mass j*(link (r i-r j)-P i j))

omit [Nonempty ι] in
theorem gradient_zero_iff {P : ι → ι → ℝ} {μ : Pool ι} {r : ι → ℝ} :
    (∀ i, rewardGradient P μ r i = 0) ↔ IsFit P μ r := by
  simp [rewardGradient, IsFit, win, mul_sub, sum_sub_distrib, (μ.positive _).ne', sub_eq_zero]

theorem response_center (ρ : Pool ι) (τ : ℝ) (r : ι → ℝ) :
    (response ρ τ (center r)).mass = (response ρ τ r).mass := by
  let c := (∑ i, r i)/(Fintype.card ι : ℝ)/τ
  have he (i) : Real.log (ρ.mass i)+center r i/τ = (Real.log (ρ.mass i)+r i/τ)-c := by
    dsimp [c,center]; ring
  funext i
  simp only [response,softmax,he,Real.exp_sub,← sum_div]
  exact div_div_div_cancel_right₀ (Real.exp_ne_zero c) ..

/-- Joint RLHF equilibrium, with centered reward and logits. The reward and policy
right-hand sides of the continuous-time update are zero. -/
def RlhfStationary (P : ι → ι → ℝ) (ρ : Pool ι) (τ α : ℝ) (p μ : Pool ι) : Prop :=
  ∃ r x : ι → ℝ, (∑ i, r i = 0) ∧ (softmax x).mass = p.mass ∧
    (∀ i, -α * rewardGradient P μ r i = 0) ∧ ∀ i, targetLogits ρ τ r i - x i = 0

/-- At any consistent stationary pool, DPO and RLHF have the same stationary policies.
The stationary history condition specializes the pool to p. -/
theorem reward_targets {P : ι → ι → ℝ} (ρ p μ : Pool ι) (τ : ℝ) {α : ℝ} (hα : 0 < α) :
    RlhfStationary P ρ τ α p μ ↔ IsDpoFixed P ρ τ p μ := by
  constructor
  · rintro ⟨r,x,_,hx,hg,hy⟩
    have hf := gradient_zero_iff.mp (fun i => (mul_eq_zero.mp (hg i)).resolve_left (neg_ne_zero.mpr hα.ne'))
    have he : targetLogits ρ τ r = x := funext fun i => sub_eq_zero.mp (hy i)
    refine ⟨r,hf,?_⟩
    rw [← he,targetLogits,softmax_center] at hx
    exact hx
  · rintro ⟨r,hr,hp⟩
    refine ⟨center r, targetLogits ρ τ (center r), ?_, ?_, ?_, fun i => sub_self _⟩
    · have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
      simp [center,sum_sub_distrib,nsmul_eq_mul]
      field_simp
      ring
    · rw [targetLogits,softmax_center]
      exact (response_center ρ τ r).trans hp
    · have hc : IsFit P μ (center r) := by simpa [IsFit,center,sub_sub_sub_cancel_right] using hr
      intro i
      simp [(gradient_zero_iff.mpr hc) i]

end PreferenceLearning
