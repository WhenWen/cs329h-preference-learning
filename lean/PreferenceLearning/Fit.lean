import Mathlib

/-! Finite population Bradley–Terry score equations, in the manuscript's win-rate units. -/
namespace PreferenceLearning
open Finset
open scoped BigOperators

variable {ι : Type*} [Fintype ι] [Nonempty ι]

@[ext] structure Pool (ι : Type*) [Fintype ι] where
  mass : ι → ℝ
  positive : ∀ i, 0 < mass i
  total : ∑ i, mass i = 1

def win (P : ι → ι → ℝ) (μ : Pool ι) (i : ι) : ℝ := ∑ j, μ.mass j * P i j

noncomputable def link (x : ℝ) : ℝ := (1 + Real.exp (-(4 * x)))⁻¹

theorem link_strictMono : StrictMono link := by
  intro a b h
  apply (inv_lt_inv₀ (by positivity : 0 < 1 + Real.exp (-(4 * a)))
    (by positivity : 0 < 1 + Real.exp (-(4 * b)))).2
  exact add_lt_add_right (Real.exp_lt_exp.mpr (show -(4*b) < -(4*a) by linarith)) _

def IsFit (P : ι → ι → ℝ) (μ : Pool ι) (r : ι → ℝ) : Prop :=
  ∀ i, ∑ j, μ.mass j * link (r i - r j) = win P μ i

/-- The weighted ranking theorem includes exact agreement on ties. -/
theorem fit_ranking {P : ι → ι → ℝ} {μ : Pool ι} {r : ι → ℝ} (hr : IsFit P μ r)
    (i k : ι) : (r i < r k ↔ win P μ i < win P μ k) ∧
                 (r i = r k ↔ win P μ i = win P μ k) := by
  let f := fun t : ℝ => ∑ j, μ.mass j * link (t - r j)
  have hf : StrictMono f := by
    intro a b hab
    exact sum_lt_sum_of_nonempty (s := univ) univ_nonempty fun j _ =>
      mul_lt_mul_of_pos_left (link_strictMono (sub_lt_sub_right hab _)) (μ.positive j)
  change (r i < r k ↔ _ ) ∧ (r i = r k ↔ _)
  rw [← hr i, ← hr k]
  exact ⟨hf.lt_iff_lt.symm, hf.injective.eq_iff.symm⟩

/-- Two solutions of the score equations for a single full-support pool differ by a constant. -/
theorem fit_unique_mod_constant {P : ι → ι → ℝ} {μ : Pool ι} {r s : ι → ℝ}
    (hr : IsFit P μ r) (hs : IsFit P μ s) : ∃ c, ∀ i, r i = s i + c := by
  classical
  obtain ⟨k, _, hk⟩ := exists_max_image univ (fun i => r i - s i) univ_nonempty
  refine ⟨r k - s k, fun i => ?_⟩
  have hle (j : ι) : s k - s j ≤ r k - r j := by
    have := hk j (mem_univ j)
    linarith
  have heq : ∑ j, μ.mass j * link (s k - s j) = ∑ j, μ.mass j * link (r k - r j) :=
    (hs k).trans (hr k).symm
  have hki : s k - s i = r k - r i := by
    apply le_antisymm (hle i)
    by_contra! h
    have hlt : ∑ j, μ.mass j * link (s k - s j) < ∑ j, μ.mass j * link (r k - r j) := by
      apply sum_lt_sum
      · exact fun j _ => mul_le_mul_of_nonneg_left (link_strictMono.monotone (hle j)) (μ.positive j).le
      · exact ⟨i, mem_univ _, mul_lt_mul_of_pos_left (link_strictMono h) (μ.positive i)⟩
    exact hlt.ne heq
  linarith

theorem centered_fit_unique {P : ι → ι → ℝ} {μ : Pool ι} {r s : ι → ℝ}
    (hr : IsFit P μ r) (hs : IsFit P μ s) (cr : ∑ i, r i = 0) (cs : ∑ i, s i = 0) :
    r = s := by
  obtain ⟨c, hc⟩ := fit_unique_mod_constant hr hs
  have h : (∑ i, r i) = (∑ i, s i) + (Fintype.card ι : ℝ) * c := by
    simp [hc, sum_add_distrib, nsmul_eq_mul]
  rw [cr, cs, zero_add] at h
  have hc0 := (mul_eq_zero.mp h.symm).resolve_left (by exact_mod_cast Fintype.card_ne_zero)
  funext i
  simp [hc, hc0]

/-- A common solution across the entire interior represents every pair probability exactly. -/
theorem pool_independent_iff_exact (P : ι → ι → ℝ) (r : ι → ℝ) :
    (∀ μ : Pool ι, IsFit P μ r) ↔ ∀ i j, link (r i - r j) = P i j := by
  classical
  constructor
  · intro h i k
    let d := fun j => link (r i - r j) - P i j
    have annihilate (w : ι → ℝ) (hw : ∀ j, 0 < w j) : ∑ j, w j * d j = 0 := by
      let Z := ∑ j, w j
      have hZ : 0 < Z := sum_pos (fun j _ => hw j) univ_nonempty
      let μ : Pool ι := ⟨fun j => w j / Z, fun j => div_pos (hw j) hZ,
        by rw [← sum_div]; exact div_self hZ.ne'⟩
      have hh := h μ i
      unfold win at hh
      have hz : ∑ j, μ.mass j * d j = 0 := by
        simpa [d, mul_sub, sum_sub_distrib] using sub_eq_zero.mpr hh
      have he : (∑ j, w j * d j) / Z = 0 := by
        rw [sum_div]
        convert hz using 1
        apply sum_congr rfl
        intro j _
        change _ = w j / Z * d j
        ring
      exact (div_eq_zero_iff.mp he).resolve_right hZ.ne'
    have h1 := annihilate (fun _ => 1) (fun _ => one_pos)
    have h2 := annihilate (fun j => 1 + if j = k then 1 else 0)
      (fun j => by by_cases hj : j = k <;> simp [hj])
    simp only [one_mul] at h1
    simp [add_mul, sum_add_distrib, ite_mul, h1] at h2
    exact sub_eq_zero.mp h2
  · intro h μ i
    simp [win, h]

end PreferenceLearning
