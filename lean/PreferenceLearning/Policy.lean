import PreferenceLearning.PopulationLoss

namespace PreferenceLearning
open Finset Filter
open scoped Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def softmax (x : ι → ℝ) : Pool ι where
  mass i := Real.exp (x i) / ∑ j, Real.exp (x j)
  positive i := div_pos (Real.exp_pos _) (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty)
  total := by rw [← sum_div]; exact div_self (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne'

noncomputable def center (x : ι → ℝ) (i : ι) : ℝ := x i - (∑ j, x j) / Fintype.card ι

theorem softmax_center (x : ι → ℝ) : (softmax (center x)).mass = (softmax x).mass := by
  funext i
  simp [softmax, center, Real.exp_sub, ← sum_div, div_div_div_cancel_right₀]

noncomputable def targetLogits (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) :=
  center (fun i => Real.log (ρ.mass i) + s i / τ)

/-- Closed form of either fixed-pool policy, given its score vector. -/
theorem response_formula (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) (i : ι) :
    (softmax (targetLogits ρ τ s)).mass i =
    ρ.mass i * Real.exp (s i/τ) / ∑ j, ρ.mass j * Real.exp (s j/τ) := by
  rw [targetLogits, softmax_center]
  simp [softmax, Real.exp_add, Real.exp_log (ρ.positive _)]

def step (η : ℝ) (y x : ι → ℝ) : ι → ℝ := fun i => (1-η)*x i + η*y i

omit [Fintype ι] [Nonempty ι] in
theorem fixed_pool_iterates (η : ℝ) (y x : ι → ℝ) (n : ℕ) (i : ι) :
    (step η y)^[n] x i = y i + (1-η)^n*(x i-y i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', step, ih, pow_succ]
    ring

/-- Fixed-pool dynamics converge from arbitrary finite logits, with the exact geometric error. -/
theorem fixed_pool_convergence {η : ℝ} (hη : 0 < η) (hη1 : η ≤ 1) (y x : ι → ℝ) :
    (∃! z, step η y z = z) ∧ Tendsto (fun n : ℕ => (step η y)^[n] x) atTop (𝓝 y) ∧
    Tendsto (fun n : ℕ => (softmax ((step η y)^[n] x)).mass) atTop (𝓝 (softmax y).mass) := by
  have ht : Tendsto (fun n : ℕ => (step η y)^[n] x) atTop (𝓝 y) := by
    apply tendsto_pi_nhds.mpr
    intro i
    simp_rw [fixed_pool_iterates]
    have hg := tendsto_pow_atTop_nhds_zero_of_lt_one (sub_nonneg.mpr hη1)
      (show 1-η < 1 by linarith)
    simpa using (hg.mul_const (x i-y i)).const_add (y i)
  refine ⟨⟨y, ?_, ?_⟩, ht, ?_⟩
  · funext i
    dsimp [step]
    ring
  · intro z hz
    funext i
    have h := congrFun hz i
    dsimp [step] at h
    exact sub_eq_zero.mp ((mul_eq_zero.mp (show η*(z i-y i)=0 by linarith)).resolve_left hη.ne')
  · have hc : Continuous (fun z : ι → ℝ => (softmax z).mass) := by
      unfold softmax
      fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
    exact (hc.tendsto y).comp ht

/-- The report's two score choices for a fixed pool. -/
theorem offline_targets (P : ι → ι → ℝ) (hP : Admissible P) (ν ρ : Pool ι)
    {τ η : ℝ} (_hτ : 0 < τ) (hη : 0 < η) (hη1 : η ≤ 1) :
    ∃ r, IsFit P ν r ∧ (∑ i, r i = 0) ∧ ∀ s ∈
      ({r, win (fun i j => P i j-1/2) ν} : Set (ι → ℝ)), ∀ x : ι → ℝ,
        (∃! z, step η (targetLogits ρ τ s) z = z) ∧
        Tendsto (fun n : ℕ => (softmax ((step η (targetLogits ρ τ s))^[n] x)).mass)
          atTop (𝓝 fun i => ρ.mass i * Real.exp (s i/τ) / ∑ j, ρ.mass j * Real.exp (s j/τ)) := by
  obtain ⟨r, ⟨hc, _, hf, _⟩, _⟩ := weighted_ranking P hP ν
  refine ⟨r,hf,hc,fun s _ x => ?_⟩
  obtain ⟨hfix, _, hconv⟩ := fixed_pool_convergence hη hη1 (targetLogits ρ τ s) x
  exact ⟨hfix, (show (softmax (targetLogits ρ τ s)).mass = _ from funext (response_formula ρ τ s)) ▸ hconv⟩

end PreferenceLearning
