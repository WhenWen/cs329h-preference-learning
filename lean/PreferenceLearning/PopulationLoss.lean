import PreferenceLearning.Fit

namespace PreferenceLearning
open Finset
open scoped BigOperators Topology
variable {ι : Type*} [Fintype ι] [Nonempty ι]

structure Admissible (P : ι → ι → ℝ) : Prop where
  pos : ∀ i j, 0 < P i j
  lt_one : ∀ i j, P i j < 1
  reciprocal : ∀ i j, P i j + P j i = 1

/-- Bernoulli cross entropy at the scaled logit difference. -/
noncomputable def pairLoss (p x : ℝ) := Real.log (1 + Real.exp (4*x)) - 4*p*x

/-- Sum over independent draws. Off-diagonal unordered pairs occur twice. -/
noncomputable def populationLoss (P : ι → ι → ℝ) (μ : Pool ι) (r : ι → ℝ) :=
  ∑ i, ∑ j, μ.mass i * μ.mass j * pairLoss (P i j) (r i - r j)

private theorem pairLoss_lower (p x : ℝ) : 4*(1-p)*x ≤ pairLoss p x := by
  have he := Real.log_le_log (Real.exp_pos (4*x))
    (show Real.exp (4*x) ≤ 1 + Real.exp (4*x) by linarith)
  rw [Real.log_exp] at he
  unfold pairLoss
  linarith

private theorem pairLoss_nonneg {p x : ℝ} (hp : 0 ≤ p) (hq : p ≤ 1) :
    0 ≤ pairLoss p x := by
  by_cases hx : 0 ≤ x
  · exact le_trans (mul_nonneg (mul_nonneg (by norm_num) (sub_nonneg.mpr hq)) hx) (pairLoss_lower p x)
  · have hl := Real.log_nonneg (by linarith [Real.exp_pos (4*x)] : 1 ≤ 1+Real.exp (4*x))
    unfold pairLoss
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hp (le_of_not_ge hx)]

theorem loss_exists_min (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι) :
    ∃ r, ∀ s, populationLoss P μ r ≤ populationLoss P μ s := by
  classical
  let L := populationLoss P μ
  let k : ι := Classical.arbitrary ι
  let w := fun i j => 4 * (μ.mass i * μ.mass j) * (1-P i j)
  have hw (i j) : 0 < w i j := by
    dsimp [w]
    exact mul_pos (mul_pos (by norm_num) (mul_pos (μ.positive i) (μ.positive j)))
      (sub_pos.mpr (hP.lt_one i j))
  have terms (s : ι → ℝ) (a b) : 0 ≤ μ.mass a * μ.mass b * pairLoss (P a b) (s a-s b) :=
    mul_nonneg (mul_nonneg (μ.positive a).le (μ.positive b).le)
      (pairLoss_nonneg (hP.pos a b).le (hP.lt_one a b).le)
  have bound (s : ι → ℝ) (i j) : s i - s j ≤ L s / w i j := by
    apply (le_div_iff₀ (hw i j)).mpr
    calc
      _ = μ.mass i * μ.mass j * (4*(1-P i j)*(s i-s j)) := by dsimp [w]; ring
      _ ≤ μ.mass i * μ.mass j * pairLoss (P i j) (s i-s j) :=
        mul_le_mul_of_nonneg_left (pairLoss_lower _ _) (mul_nonneg (μ.positive i).le (μ.positive j).le)
      _ ≤ ∑ b, μ.mass i * μ.mass b * pairLoss (P i b) (s i-s b) :=
        single_le_sum (fun a _ => terms s i a) (mem_univ j)
      _ ≤ L s := single_le_sum (fun a _ => sum_nonneg (fun b _ => terms s a b)) (mem_univ i)
  let lo := fun i => -(L 0 / w k i)
  let hi := fun i => L 0 / w i k
  have recenter (s : ι → ℝ) (hs : L s ≤ L 0) :
      (fun i => s i-s k) ∈ Set.Icc lo hi := by
    constructor
    · intro i
      have hh := (bound s k i).trans (div_le_div_of_nonneg_right hs (hw k i).le)
      dsimp [lo]
      linarith
    · exact fun i => (bound s i k).trans (div_le_div_of_nonneg_right hs (hw i k).le)
  have hzero : (0 : ι → ℝ) ∈ Set.Icc lo hi := by simpa using recenter 0 le_rfl
  have cont : Continuous L := by
    unfold L populationLoss pairLoss
    fun_prop (disch := intro x; positivity)
  obtain ⟨r, _, hr⟩ := isCompact_Icc.exists_isMinOn ⟨0, hzero⟩ cont.continuousOn
  refine ⟨r, fun s => ?_⟩
  by_cases hs : L s ≤ L 0
  · have h := hr (recenter s hs)
    simpa [L, populationLoss, sub_sub_sub_cancel_right] using h
  · exact (hr hzero).trans (le_of_not_ge hs)

theorem link_neg (x : ℝ) : link (-x) = 1-link x := by
  simp only [link, mul_neg, neg_neg, Real.exp_neg]
  field_simp
  ring

private theorem pairLoss_deriv (p x : ℝ) :
    HasDerivAt (pairLoss p) (4*(link x-p)) x := by
  have e := ((hasDerivAt_id x).const_mul 4).exp
  have h := ((e.const_add 1).log (by positivity)).sub ((hasDerivAt_id x).const_mul (4*p))
  convert h using 1
  simp [link, Real.exp_neg]
  field_simp
  ring

omit [Nonempty ι] in
/-- Derivative in an arbitrary logit direction, pairing the score residual with that direction. -/
theorem loss_directional_deriv (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι)
    (r v : ι → ℝ) : HasDerivAt (fun t : ℝ => populationLoss P μ (fun i => r i + t*v i))
    (8 * ∑ i, v i * μ.mass i * (∑ j, μ.mass j * (link (r i-r j)-P i j))) 0 := by
  let a := fun i j => μ.mass i * μ.mass j * (link (r i-r j)-P i j)
  have skew (i j) : a j i = -a i j := by
    dsimp [a]
    rw [show r j-r i = -(r i-r j) by ring, link_neg]
    have hh := hP.reciprocal i j
    rw [show P j i = 1-P i j by linarith]
    ring
  have hterm (i j) : HasDerivAt
      (fun t : ℝ => μ.mass i * μ.mass j * pairLoss (P i j) ((r i+t*v i)-(r j+t*v j)))
      (4*(a i j*v i-a i j*v j)) 0 := by
    have e := (((hasDerivAt_id (0:ℝ)).mul_const (v i)).const_add (r i)).sub
      (((hasDerivAt_id (0:ℝ)).mul_const (v j)).const_add (r j))
    have h := ((pairLoss_deriv (P i j) _).comp 0 e).const_mul (μ.mass i * μ.mass j)
    convert h using 1
    simp [a, id]
    ring
  have hh := HasDerivAt.fun_sum (u := univ) (fun i _ =>
    HasDerivAt.fun_sum (u := univ) (fun j _ => hterm i j))
  change HasDerivAt _ _ _ at hh
  convert hh using 1
  · simp only [← mul_sum, sum_sub_distrib]
    have swap : (∑ i, ∑ j, a i j*v j) = -(∑ i, ∑ j, a i j*v i) := by
      rw [sum_comm]
      simp only [← sum_neg_distrib]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      rw [skew i j, neg_mul]
    rw [swap]
    have he : (∑ i, v i * μ.mass i * (∑ j, μ.mass j * (link (r i-r j)-P i j))) =
        ∑ i, ∑ j, a i j*v i := by
      simp only [mul_sum]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      dsimp [a]
      ring
    rw [he]
    ring

omit [Nonempty ι] in
theorem loss_min_isFit {P : ι → ι → ℝ} (hP : Admissible P) {μ : Pool ι} {r : ι → ℝ}
    (hr : ∀ s, populationLoss P μ r ≤ populationLoss P μ s) : IsFit P μ r := by
  classical
  intro k
  let v : ι → ℝ := fun i => if k=i then 1 else 0
  let F := fun t : ℝ => populationLoss P μ (fun i => r i+t*v i)
  have hm : IsLocalMin F 0 := by
    apply (isMinOn_univ_iff.mpr ?_).isLocalMin Filter.univ_mem
    intro t
    simpa [F] using hr (fun i => r i+t*v i)
  have hz := hm.deriv_eq_zero
  rw [show deriv F 0 = _ from (loss_directional_deriv P hP μ r v).deriv] at hz
  simp [v, ite_mul] at hz
  unfold win
  have hμ := (μ.positive k).ne'
  simp_all [mul_sub, sum_sub_distrib, sub_eq_zero]

/-- T1. The normalized fit exists uniquely, is a minimizer, and ranks every pair including ties. -/
theorem weighted_ranking (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι) :
    ∃! r : ι → ℝ, (∑ i, r i = 0) ∧ (∀ s, populationLoss P μ r ≤ populationLoss P μ s) ∧
      IsFit P μ r ∧ ∀ i k, (r i < r k ↔ win P μ i < win P μ k) ∧
                            (r i = r k ↔ win P μ i = win P μ k) := by
  obtain ⟨s, hs⟩ := loss_exists_min P hP μ
  let r := fun i => s i - (∑ j, s j) / Fintype.card ι
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hc : ∑ i, r i = 0 := by
    simp [r, sum_sub_distrib, nsmul_eq_mul]
    field_simp
    ring
  have hr (v) : populationLoss P μ r ≤ populationLoss P μ v := by
    simpa [r, populationLoss, sub_sub_sub_cancel_right] using hs v
  have hf := loss_min_isFit hP hr
  exact ⟨r, ⟨hc, hr, hf, fit_ranking hf⟩, fun y h => centered_fit_unique h.2.2.1 hf h.1 hc⟩

end PreferenceLearning
