import PreferenceLearning.DPO

namespace PreferenceLearning
open Finset

variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
private theorem fit_cross_zero {P : ι → ι → ℝ} (hP : Admissible P) {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) (v : ι → ℝ) :
    ∑ i, ∑ j, (v i*μ.mass j - μ.mass i*v j) * (link (r i-r j)-P i j) = 0 := by
  let T := fun i j => link (r i-r j)-P i j
  have skew (i j) : T j i = -T i j := by
    dsimp [T]
    rw [show r j-r i = -(r i-r j) by ring, link_neg]
    linarith [hP.reciprocal i j]
  have hrow (i) : ∑ j, μ.mass j * T i j = 0 := by
    simpa [T, mul_sub, sum_sub_distrib, win] using sub_eq_zero.mpr (hr i)
  have z : ∑ i, ∑ j, v i*μ.mass j*T i j = 0 := by simp only [mul_assoc, ← mul_sum, hrow, mul_zero, sum_const_zero]
  have z' : ∑ i, ∑ j, μ.mass i*v j*T i j = 0 := by
    trans -(∑ i, ∑ j, v i*μ.mass j*T i j)
    · trans ∑ i, ∑ j, μ.mass j*v i*T j i
      · exact sum_comm
      simp only [← sum_neg_distrib]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      rw [skew i j]; ring
    · simp [z]
  change ∑ i, ∑ j, _ * T i j = 0
  simp only [sub_mul, sum_sub_distrib, z, z', sub_self]

/-- Direct uniqueness proof by comparing the two fitted tournaments pair by pair. -/
theorem dpo_on_policy_unique {P : ι → ι → ℝ} (hP : Admissible P) {ρ p q : Pool ι}
    {τ : ℝ} (hτ : 0 < τ) (hp : IsDpoFixed P ρ τ p p) (hq : IsDpoFixed P ρ τ q q) : p = q := by
  obtain ⟨r,hr,hpr⟩ := hp
  obtain ⟨s,hs,hqs⟩ := hq
  obtain ⟨c,hc⟩ := response_log ρ τ r
  obtain ⟨k,hk⟩ := response_log ρ τ s
  rw [hpr] at hc
  rw [hqs] at hk
  let a := fun i j => p.mass i*q.mass j - q.mass i*p.mass j
  let b := fun i j => link (r i-r j)-link (s i-s j)
  have sign (i j) : 0 < a i j ↔ 0 < b i j := by
    change 0 < _ - _ ↔ 0 < _ - _
    rw [sub_pos,sub_pos,link_strictMono.lt_iff_lt]
    rw [← Real.log_lt_log_iff (mul_pos (q.positive i) (p.positive j)) (mul_pos (p.positive i) (q.positive j))]
    rw [Real.log_mul (q.positive i).ne' (p.positive j).ne',
      Real.log_mul (p.positive i).ne' (q.positive j).ne',hc,hc,hk,hk]
    field_simp
    constructor <;> intro h <;> linarith
  have revA (i j) : a j i = -a i j := by dsimp [a]; ring
  have revB (i j) : b j i = -b i j := by
    dsimp [b]
    rw [show r j-r i = -(r i-r j) by ring, show s j-s i = -(s i-s j) by ring,link_neg,link_neg]
    ring
  have hsneg (i j) : a i j < 0 ↔ b i j < 0 := by simpa [revA i j, revB i j] using sign j i
  have pos (i j) (hn : a i j ≠ 0) : 0 < a i j*b i j := by
    rcases lt_or_gt_of_ne hn with h|h
    · exact mul_pos_of_neg_of_neg h ((hsneg i j).mp h)
    · exact mul_pos h ((sign i j).mp h)
  have nonneg (i j) : 0 ≤ a i j*b i j := by
    by_cases h : a i j = 0
    · simp [h]
    · exact (pos i j h).le
  have ze := fit_cross_zero hP hr q.mass
  have zf := fit_cross_zero hP hs p.mass
  have expand (i j) : a i j*b i j =
      -((q.mass i*p.mass j-p.mass i*q.mass j)*(link (r i-r j)-P i j)) -
       (p.mass i*q.mass j-q.mass i*p.mass j)*(link (s i-s j)-P i j) := by dsimp [a,b]; ring
  have zero : ∑ i, ∑ j, a i j*b i j = 0 := by simp only [expand,sum_sub_distrib,sum_neg_distrib,ze,zf]; ring
  have az (i j) : a i j = 0 := by
    have hi := (sum_eq_zero_iff_of_nonneg (fun k _ => sum_nonneg (fun l _ => nonneg k l))).mp zero i (mem_univ i)
    have hij := (sum_eq_zero_iff_of_nonneg (fun k _ => nonneg i k)).mp hi j (mem_univ j)
    by_contra hn
    exact (pos i j hn).ne' hij
  apply Pool.ext
  funext i
  have h : ∑ j, a i j = 0 := by simp [az]
  simpa [a,sum_sub_distrib,← mul_sum,p.total,q.total,sub_eq_zero] using h

end PreferenceLearning
