import PreferenceLearning.Policy
import FixedPointTheorems.brouwer

namespace PreferenceLearning
open Finset
open scoped BigOperators Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def action (A : ι → ι → ℝ) (p : ι → ℝ) (i : ι) := ∑ j, A i j*p j

noncomputable def ipoScore (A : ι → ι → ℝ) (ε : ℝ) (ν : Pool ι) (p : ι → ℝ) :=
  action A (fun j => (1-ε)*p j+ε*ν.mass j)

noncomputable def response (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) : Pool ι :=
  softmax (fun i => Real.log (ρ.mass i) + s i/τ)

theorem response_log (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) :
    ∃ c : ℝ, ∀ i, Real.log ((response ρ τ s).mass i) = Real.log (ρ.mass i) + s i/τ - c := by
  let x := fun i => Real.log (ρ.mass i) + s i/τ
  refine ⟨Real.log (∑ j, Real.exp (x j)), fun i => ?_⟩
  change Real.log (Real.exp (x i) / ∑ j, Real.exp (x j)) = x i - _
  rw [Real.log_div (Real.exp_pos _).ne' (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne',
    Real.log_exp]

omit [Nonempty ι] in
theorem skew_quadratic (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j) (d : ι → ℝ) :
    ∑ i, d i * action A d i = 0 := by
  unfold action
  simp_rw [mul_sum]
  have h : (∑ i, ∑ j, d i * (A i j*d j)) = -(∑ i, ∑ j, d i*(A i j*d j)) := by
    trans ∑ i, ∑ j, d j * (A j i*d i)
    · exact sum_comm
    simp only [← sum_neg_distrib]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    rw [hA i j]
    ring
  linarith

private theorem ipo_fixed_unique (ρ ν p q : Pool ι) {τ ε : ℝ} (hτ : 0 < τ)
    (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j)
    (hp : (response ρ τ (ipoScore A ε ν p.mass)).mass = p.mass)
    (hq : (response ρ τ (ipoScore A ε ν q.mass)).mass = q.mass) : p.mass = q.mass := by
  obtain ⟨c, hc⟩ := response_log ρ τ (ipoScore A ε ν p.mass)
  obtain ⟨k, hk⟩ := response_log ρ τ (ipoScore A ε ν q.mass)
  rw [hp] at hc
  rw [hq] at hk
  let d := fun i => p.mass i - q.mass i
  have hd : ∑ i, d i = 0 := by simp [d, sum_sub_distrib, p.total, q.total]
  have hs (i) : ipoScore A ε ν p.mass i - ipoScore A ε ν q.mass i = (1-ε)*action A d i := by
    simp only [ipoScore, action, ← sum_sub_distrib, mul_sum]
    apply sum_congr rfl
    intro j _
    dsimp [d]
    ring
  have ht (i) : d i * (Real.log (p.mass i)-Real.log (q.mass i)) =
      ((1-ε)/τ) * (d i * action A d i) + (k-c)*d i := by
    rw [hc, hk]
    have hh := hs i
    field_simp
    linear_combination d i * hh
  have hsum : ∑ i, d i * (Real.log (p.mass i)-Real.log (q.mass i)) = 0 := by
    simp only [ht, sum_add_distrib, ← mul_sum, hd, skew_quadratic A hA, mul_zero, add_zero]
  have prod (i) : 0 ≤ d i*(Real.log (p.mass i)-Real.log (q.mass i)) := by
    rcases le_total (p.mass i) (q.mass i) with h|h
    · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h)
        (sub_nonpos.mpr (Real.log_le_log (p.positive _) h))
    · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (Real.log_le_log (q.positive _) h))
  funext i
  have hi := (sum_eq_zero_iff_of_nonneg (fun j _ => prod j)).mp hsum i (mem_univ i)
  rcases mul_eq_zero.mp hi with h|h
  · exact sub_eq_zero.mp h
  · exact Real.log_injOn_pos (p.positive _) (q.positive _) (sub_eq_zero.mp h)

/-- Existence and uniqueness of the IPO population target at every mixing share. -/
theorem ipo_fixed_point (ρ ν : Pool ι) {τ : ℝ} (hτ : 0 < τ) (ε : ℝ)
    (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j) :
    ∃! p : Pool ι, (response ρ τ (ipoScore A ε ν p.mass)).mass = p.mass := by
  classical
  let S := stdSimplex ℝ ι
  let g := fun p : ι → ℝ => response ρ τ (ipoScore A ε ν p)
  have maps (p) : (g p).mass ∈ S := ⟨fun i => ((g p).positive i).le, (g p).total⟩
  have cg : Continuous (fun p => (g p).mass) := by
    unfold g response softmax ipoScore action
    fun_prop (disch := intro p; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  let f : C(S,S) := ⟨fun p => ⟨_, maps p.val⟩, (cg.comp continuous_subtype_val).subtype_mk _⟩
  obtain ⟨p, hp⟩ := brouwer_fixed_point S (convex_stdSimplex _ _) (isCompact_stdSimplex _ _)
    ⟨ρ.mass, fun i => (ρ.positive i).le, ρ.total⟩ f
  have hh : (g p.val).mass = p.val := congrArg Subtype.val hp
  have hfix : (g (g p.val).mass).mass = (g p.val).mass  := congrArg (fun v => (g v).mass) hh
  refine ⟨g p.val, hfix, fun q hq => ?_⟩
  have he := ipo_fixed_unique ρ ν q (g p.val) hτ A hA hq hfix
  exact Pool.ext he

end PreferenceLearning
