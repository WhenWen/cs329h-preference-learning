import PreferenceLearning.PopulationLoss

namespace PreferenceLearning
open Finset
open scoped BigOperators Classical

variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
/-- At a stationary fit, the weighted residual flux through every cut is zero. -/
private theorem cut_flux {P : ι → ι → ℝ} (hP : Admissible P) {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) (U : Finset ι) :
    ∑ i ∈ U, ∑ j ∈ Uᶜ, μ.mass i * μ.mass j * (link (r i-r j)-P i j) = 0 := by
  classical
  let a := fun i j => μ.mass i * μ.mass j * (link (r i-r j)-P i j)
  have skew (i j) : a j i = -a i j := by
    dsimp [a]
    rw [show r j-r i = -(r i-r j) by ring, link_neg]
    have := hP.reciprocal i j
    rw [show P j i = 1-P i j by linarith]
    ring
  have hin : ∑ i ∈ U, ∑ j ∈ U, a i j = 0 := by
    have h : (∑ i ∈ U, ∑ j ∈ U, a i j) = -(∑ i ∈ U, ∑ j ∈ U, a i j) := by
      trans ∑ i ∈ U, ∑ j ∈ U, a j i
      · exact sum_comm
      simp only [← sum_neg_distrib]
      exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => skew i j
    linarith
  have hrow (i) : ∑ j, a i j = 0 := by
    have h := sub_eq_zero.mpr (hr i)
    unfold win at h
    simp only [a, mul_assoc, ← mul_sum, mul_sub, sum_sub_distrib]
    rw [← mul_sub, h, mul_zero]
  change ∑ i ∈ U, ∑ j ∈ Uᶜ, a i j = 0
  have h : (∑ i ∈ U, ∑ j ∈ U, a i j) + (∑ i ∈ U, ∑ j ∈ Uᶜ, a i j) = 0 := by
    simp only [← sum_add_distrib, sum_add_sum_compl, hrow, sum_const_zero]
  simpa [hin] using h

omit [Nonempty ι] in
/-- A sorted score cannot be separated from every smaller score by more than D. -/
private theorem predecessor {P : ι → ι → ℝ} (hP : Admissible P) {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) {D : ℝ} (hD : ∀ i j, P i j ≤ link D)
    (i : ι) (h : ∃ j, r j < r i) : ∃ j, r j < r i ∧ r i-r j ≤ D := by
  classical
  by_contra! hn
  let U := univ.filter fun k => r i ≤ r k
  have hui : i ∈ U := by simp [U]
  obtain ⟨k,hk⟩ := h
  have hkc : k ∈ Uᶜ := by simpa [U] using hk
  have ht (a) (ha : a ∈ U) (b) (hb : b ∈ Uᶜ) :
      0 < μ.mass a * μ.mass b * (link (r a-r b)-P a b) := by
    have ha' : r i ≤ r a := (mem_filter.mp ha).2
    have hb' : r b < r i := by simpa [U] using hb
    have hh := hn b hb'
    exact mul_pos (mul_pos (μ.positive _) (μ.positive _))
      (sub_pos.mpr ((hD a b).trans_lt (link_strictMono (by linarith))))
  have pos := sum_pos (fun a ha => sum_pos (ht a ha) ⟨k,hkc⟩) ⟨i,hui⟩
  exact pos.ne' (cut_flux hP hr U)

omit [Nonempty ι] in
theorem fit_range_of_link_bound {P : ι → ι → ℝ} (hP : Admissible P) {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) {D : ℝ} (hD0 : 0 ≤ D) (hD : ∀ i j, P i j ≤ link D) (i j : ι) :
    r i-r j ≤ ((Fintype.card ι : ℝ)-1)*D := by
  classical
  let lower := fun i => univ.filter fun j => r j < r i
  have ltcard (a b) (h : r a < r b) : (lower a).card < (lower b).card := by
    apply card_lt_card
    apply ssubset_iff_subset_ne.mpr
    refine ⟨fun k hk => mem_filter.mpr ⟨mem_univ _, ((mem_filter.mp hk).2.trans h)⟩, ?_⟩
    intro he
    have ha : a ∈ lower b := by simpa [lower] using h
    rw [← he] at ha
    simp [lower] at ha
  have aux (a : ι) : r a-r j ≤ ((lower a).card : ℝ)*D := by
    induction a using (measure (fun k => (lower k).card)).wf.induction with
    | h a ih =>
      by_cases h : r j < r a
      · obtain ⟨b, hba, hdiff⟩ := predecessor hP hr hD a ⟨j,h⟩
        have hlt := ltcard b a hba
        have hb := ih b hlt
        have hh : ((lower b).card : ℝ)+1 ≤ (lower a).card := by exact_mod_cast hlt
        nlinarith [mul_le_mul_of_nonneg_right hh hD0]
      · exact (sub_nonpos.mpr (le_of_not_gt h)).trans (by positivity)
  have hlt : (lower i).card < Fintype.card ι := by
    apply card_lt_card
    apply ssubset_iff_subset_ne.mpr
    exact ⟨subset_univ _, fun he => by have h := he ▸ (show i ∉ lower i by simp [lower]); simp at h⟩
  apply (aux i).trans
  apply mul_le_mul_of_nonneg_right _ hD0
  have hh : ((lower i).card : ℝ)+1 ≤ Fintype.card ι := by exact_mod_cast hlt
  linarith

omit [Nonempty ι] in
/-- The manuscript's explicit bound for any positive lower bound on the pair probabilities
and their complements. -/
theorem score_range {P : ι → ι → ℝ} (hP : Admissible P) {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) {δ : ℝ} (hδ : 0 < δ) (hl : ∀ i j, δ ≤ P i j)
    (i j : ι) : r i-r j ≤ (Fintype.card ι-1 : ℝ)/4 * Real.log ((1-δ)/δ) := by
  have hhalf : δ ≤ 1/2 := by linarith [hl i i, hP.reciprocal i i]
  have hpos : 0 < 1-δ := by linarith
  have hratio : 1 ≤ (1-δ)/δ := (le_div_iff₀ hδ).mpr (by linarith)
  let D := Real.log ((1-δ)/δ)/4
  have linkD : link D = 1-δ := by
    unfold link D
    rw [show 4*(Real.log ((1-δ)/δ)/4) = Real.log ((1-δ)/δ) by ring, Real.exp_neg,
      Real.exp_log (div_pos hpos hδ)]
    field_simp
    ring
  have h := fit_range_of_link_bound hP hr (D := D) (div_nonneg (Real.log_nonneg hratio) (by norm_num))
    (fun a b => by rw [linkD]; linarith [hl b a, hP.reciprocal a b]) i j
  dsimp [D] at h
  linarith

end PreferenceLearning
