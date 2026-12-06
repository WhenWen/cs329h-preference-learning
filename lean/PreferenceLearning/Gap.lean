import PreferenceLearning.Equilibrium

namespace PreferenceLearning
open Finset Set

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Finite KL with the zero-mass convention implemented by multiplication by zero. -/
noncomputable def kl (p : ι → ℝ) (q : Pool ι) :=
  ∑ i, p i * (Real.log (p i) - Real.log (q.mass i))

private theorem ent_pos {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) (hne : a ≠ b) :
    0 < a*(Real.log a-Real.log b)-a+b := by
  rcases ha.eq_or_lt with h|h
  · simpa [← h] using hb
  · have hb1 : b/a ≠ 1 := by intro he; exact hne ((div_eq_one_iff_eq h.ne').mp he).symm
    have hh := Real.log_lt_sub_one_of_pos (div_pos hb h) hb1
    rw [Real.log_div hb.ne' h.ne'] at hh
    have hh' := mul_lt_mul_of_pos_right hh h
    simp only [sub_mul, div_mul_cancel₀ _ h.ne', one_mul] at hh'
    linarith

omit [Nonempty ι] in
theorem kl_nonneg_eq {p : ι → ℝ} (hp : p ∈ stdSimplex ℝ ι) (q : Pool ι) :
    0 ≤ kl p q ∧ (kl p q = 0 ↔ p = q.mass) := by
  let d := fun i => p i * (Real.log (p i)-Real.log (q.mass i)) - p i + q.mass i
  have hd (i) : 0 ≤ d i := by
    by_cases he : p i = q.mass i
    · simp [d, he]
    · exact (ent_pos (hp.1 i) (q.positive i) he).le
  have he : ∑ i, d i = kl p q := by
    simp [d, kl, sum_add_distrib, sum_sub_distrib, hp.2, q.total]
  refine ⟨he ▸ sum_nonneg (fun i _ => hd i), ?_⟩
  constructor
  · intro hz
    funext i
    by_contra hn
    exact (ent_pos (hp.1 i) (q.positive i) hn).ne'
      ((sum_eq_zero_iff_of_nonneg (fun j _ => hd j)).mp (he.trans hz) i (mem_univ i))
  · rintro rfl
    simp [kl]

noncomputable def gain (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) (p q : ι → ℝ) :=
  (∑ i, q i * action A p i) - τ * (kl q ρ - kl p ρ)

private theorem gibbs_value (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) (s : ι → ℝ) :
    ∃ v : ℝ, ∀ q ∈ stdSimplex ℝ ι,
      (∑ i, q i*s i) - τ*kl q ρ = v - τ*kl q (response ρ τ s) := by
  obtain ⟨c, hc⟩ := response_log ρ τ s
  refine ⟨τ*c, fun q hq => ?_⟩
  have point (i) : q i*s i - τ*(q i*(Real.log (q i)-Real.log (ρ.mass i))) =
      τ*c*q i - τ*(q i*(Real.log (q i)-Real.log ((response ρ τ s).mass i))) := by
    rw [hc]
    field_simp
    ring
  have hh := sum_congr (s₁ := univ) rfl (fun i _ => point i)
  simpa only [sum_sub_distrib, ← mul_sum, hq.2, mul_one, kl] using hh

/-- The regularized gap is attained by the Gibbs response, even for boundary challengers. -/
theorem regularized_gap (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j) (ρ : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) {p : ι → ℝ} (hp : p ∈ stdSimplex ℝ ι) :
    IsGreatest (gain A ρ τ p '' stdSimplex ℝ ι) (τ*kl p (response ρ τ (action A p))) := by
  let Q := response ρ τ (action A p)
  obtain ⟨v,hv⟩ := gibbs_value ρ hτ (action A p)
  have h0 := hv p hp
  rw [skew_quadratic A hA] at h0
  have hgain (q) (hq : q ∈ stdSimplex ℝ ι) :
      gain A ρ τ p q = τ * kl p Q - τ * kl q Q := by
    have h := hv q hq
    change _ = _ - τ*kl q Q at h
    change _ = _ - τ*kl p Q at h0
    unfold gain
    linarith
  have hQ : Q.mass ∈ stdSimplex ℝ ι := ⟨fun i => (Q.positive i).le,Q.total⟩
  refine ⟨⟨Q.mass,hQ,?_⟩, ?_⟩
  · rw [hgain _ hQ, (kl_nonneg_eq hQ Q).2.mpr rfl, mul_zero, sub_zero]
  · rintro _ ⟨q,hq,rfl⟩
    rw [hgain q hq]
    exact sub_le_self _ (mul_nonneg hτ.le (kl_nonneg_eq hq Q).1)

theorem nash_iff_response (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j) (ρ : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) {p : ι → ℝ} (hp : p ∈ stdSimplex ℝ ι) :
    (∀ q ∈ stdSimplex ℝ ι, gain A ρ τ p q ≤ 0) ↔ p = (response ρ τ (action A p)).mass := by
  have hh := regularized_gap A hA ρ hτ hp
  obtain ⟨hn,he⟩ := kl_nonneg_eq hp (response ρ τ (action A p))
  constructor
  · intro hall
    obtain ⟨q,hq,hmax⟩ := hh.1
    have hle := hmax ▸ hall q hq
    exact he.mp (le_antisymm (nonpos_of_mul_nonpos_right hle hτ) hn)
  · intro h q hq
    have hle := hh.2 (mem_image_of_mem _ hq)
    simpa [he.mpr h] using hle

end PreferenceLearning
