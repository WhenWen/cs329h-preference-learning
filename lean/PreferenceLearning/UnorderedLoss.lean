import PreferenceLearning.PopulationLoss

namespace PreferenceLearning
open Finset

variable {ι : Type*} [Fintype ι] [LinearOrder ι]

theorem pairLoss_crossEntropy (p x : ℝ) :
    pairLoss p x = -(p*Real.log (link x) + (1-p)*Real.log (1-link x)) := by
  have he : 0 < Real.exp (4*x) := Real.exp_pos _
  have h1 : 0 < 1 + Real.exp (4*x) := by positivity
  have hs : link x = Real.exp (4*x)/(1+Real.exp (4*x)) := by
    simp [link, Real.exp_neg]
    field_simp
    ring
  have hc : 1 - link x = 1/(1+Real.exp (4*x)) := by rw [hs]; field_simp; ring
  rw [hc, hs, Real.log_div he.ne' h1.ne', Real.log_div one_ne_zero h1.ne', Real.log_one,
    Real.log_exp]
  unfold pairLoss
  ring

noncomputable def unorderedLoss (P : ι → ι → ℝ) (μ : Pool ι) (r : ι → ℝ) :=
  ∑ i, ∑ j, if i < j then μ.mass i * μ.mass j * pairLoss (P i j) (r i-r j) else 0

/-- Including both draw orders adds the constant self-comparison term to twice the paper's loss. -/
theorem ordered_loss_identity (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι) (r : ι → ℝ) :
    populationLoss P μ r = 2*unorderedLoss P μ r + (∑ i, μ.mass i ^ 2)*Real.log 2 := by
  classical
  let t := fun i j => μ.mass i*μ.mass j*pairLoss (P i j) (r i-r j)
  have hs (i j) : t j i = t i j := by
    have h := hP.reciprocal i j
    have ex : 1 + Real.exp (4*(r j-r i)) =
        (1+Real.exp (4*(r i-r j)))/Real.exp (4*(r i-r j)) := by
      rw [show 4*(r j-r i) = -(4*(r i-r j)) by ring, Real.exp_neg]
      field_simp
      ring
    dsimp [t, pairLoss]
    rw [ex, Real.log_div (by positivity) (Real.exp_pos _).ne', Real.log_exp,
      show P j i = 1-P i j by linarith]
    ring
  have split (i j) : t i j =
      (if i < j then t i j else 0) + (if j < i then t j i else 0) +
      (if i=j then μ.mass i ^ 2 * Real.log 2 else 0) := by
    rcases lt_trichotomy i j with h|rfl|h
    · simp [h, h.not_gt, h.ne]
    · norm_num [t, pairLoss, pow_two]
    · simp [h, h.not_gt, h.ne', hs i j]
  change ∑ i, ∑ j, t i j = _
  calc
    _ = (∑ i, ∑ j, if i < j then t i j else 0) + (∑ i, ∑ j, if j < i then t j i else 0) +
        (∑ i, μ.mass i^2)*Real.log 2 := by
      conv_lhs => enter [2,i,2,j]; rw [split i j]
      simp [sum_add_distrib, sum_mul]
    _ = _ := by rw [sum_comm (f := fun i j => if j < i then t j i else 0)]; unfold unorderedLoss; dsimp [t]; ring

variable [Nonempty ι]

/-- The unique centered minimizer of the paper's unordered loss obeys the weighted score equations. -/
theorem unordered_weighted_ranking (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι) :
    ∃! r : ι → ℝ, (∑ i, r i = 0) ∧ ∀ s, unorderedLoss P μ r ≤ unorderedLoss P μ s := by
  obtain ⟨r, ⟨hc, hr, hf, _⟩, _⟩ := weighted_ranking P hP μ
  have order (v w) : populationLoss P μ v ≤ populationLoss P μ w ↔
      unorderedLoss P μ v ≤ unorderedLoss P μ w := by
    rw [ordered_loss_identity P hP μ v, ordered_loss_identity P hP μ w]
    constructor <;> intro h <;> linarith
  exact ⟨r, ⟨hc, fun s => (order r s).mp (hr s)⟩, fun y hy =>
    centered_fit_unique (loss_min_isFit hP (fun s => (order y s).mpr (hy.2 s))) hf hy.1 hc⟩

end PreferenceLearning
