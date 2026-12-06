import PreferenceLearning.Gap

namespace PreferenceLearning
open Finset Set MeasureTheory ProbabilityTheory
open scoped BigOperators

variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
private theorem finite_hoeffding (p : Pool ι) (d : ι → ℝ) (hd : ∀ i, d i ∈ Set.Icc (-1) 1)
    (t : ℝ) : ∑ i, p.mass i * Real.exp (t*(d i - ∑ j, p.mass j*d j)) ≤ Real.exp (t^2/2) := by
  letI : MeasurableSpace ι := ⊤
  letI : DiscreteMeasurableSpace ι := ⟨fun _ => trivial⟩
  have hsum : ∑ i, ENNReal.ofReal (p.mass i) = 1 := by
    rw [← ENNReal.ofReal_sum_of_nonneg (fun i _ => (p.positive i).le), p.total]
    norm_num
  let pm := PMF.ofFintype (fun i => ENNReal.ofReal (p.mass i)) hsum
  have hi (f : ι → ℝ) : ∫ i, f i ∂pm.toMeasure = ∑ i, p.mass i*f i := by
    simp [PMF.integral_eq_sum, pm, ENNReal.toReal_ofReal (p.positive _).le, smul_eq_mul]
  have hh := hasSubgaussianMGF_of_mem_Icc (μ := pm.toMeasure) (X := d)
    (a := (-1 : ℝ)) (b := 1) ((Measurable.of_discrete : Measurable d).aemeasurable)
    (Filter.Eventually.of_forall hd)
  have h := hh.mgf_le t
  rw [mgf, hi, hi] at h
  norm_num at h
  exact h

omit [Nonempty ι] in
private theorem row_bound (A : ι → ι → ℝ) (hA : ∀ i j, |A i j| ≤ 1/2) (p : Pool ι) (i) :
    action A p.mass i ∈ Set.Icc (-1/2) (1/2) := by
  have bounds (j) := abs_le.mp (hA i j)
  have hl := sum_le_sum (s := univ) (fun j _ => mul_le_mul_of_nonneg_right (bounds j).1 (p.positive j).le)
  have hu := sum_le_sum (s := univ) (fun j _ => mul_le_mul_of_nonneg_right (bounds j).2 (p.positive j).le)
  simp only [← mul_sum, p.total, mul_one] at hl hu
  exact ⟨by unfold action; linarith,hu⟩

/-- A finite Gibbs inequality for arbitrary challenger mass, including zero coordinates. -/
private theorem entropy_bound (p : Pool ι) (d q : ι → ℝ) (hq : q ∈ stdSimplex ℝ ι)
    (hd : ∀ i, d i ∈ Set.Icc (-1) 1) (t : ℝ) :
    t*((∑ i, q i*d i)-(∑ i, p.mass i*d i))-kl q p ≤ t^2/2 := by
  let m := ∑ i, p.mass i*d i
  let w := fun i => p.mass i * Real.exp (t*(d i-m))
  let Z := ∑ i, w i
  have hw (i) : 0 < w i := mul_pos (p.positive i) (Real.exp_pos _)
  have hZ : 0 < Z := sum_pos (fun i _ => hw i) univ_nonempty
  let u : Pool ι := ⟨fun i => w i/Z, fun i => div_pos (hw i) hZ,
    by rw [← sum_div]; exact div_self hZ.ne'⟩
  have hu (i) : Real.log (u.mass i) = Real.log (p.mass i)+t*(d i-m)-Real.log Z := by
    simp [u,w, Real.log_div (hw i).ne' hZ.ne', Real.log_mul (p.positive _).ne' (Real.exp_pos _).ne']
  have hh (i) : q i*(Real.log (q i)-Real.log (u.mass i)) =
      q i*(Real.log (q i)-Real.log (p.mass i)) - t*(q i*d i) + (t*m+Real.log Z)*q i := by
    rw [hu]
    ring
  have he := sum_congr (s₁ := univ) rfl (fun i _ => hh i)
  simp only [sum_add_distrib,sum_sub_distrib,← mul_sum,hq.2,mul_one] at he
  have hpos := (kl_nonneg_eq hq u).1
  unfold kl at hpos ⊢
  have hl := Real.log_le_log hZ (finite_hoeffding p d hd t)
  rw [Real.log_exp] at hl
  dsimp [m] at he
  linarith

/-- Uniform quadratic upper bound for every challenger at a mixed IPO fixed point. -/
theorem mixed_ipo_gap_bound (A : ι → ι → ℝ) (hsk : ∀ i j, A j i = -A i j)
    (hA : ∀ i j, |A i j| ≤ 1/2) (ρ ν p : Pool ι) {τ ε : ℝ} (hτ : 0 < τ)
    (hp : (response ρ τ (ipoScore A ε ν p.mass)).mass = p.mass)
    {q : ι → ℝ} (hq : q ∈ stdSimplex ℝ ι) : gain A ρ τ p.mass q ≤ ε^2/(2*τ) := by
  let d := fun i => action A p.mass i - action A ν.mass i
  have hd (i) : d i ∈ Set.Icc (-1) 1 := by
    obtain ⟨h₁,h₂⟩ := row_bound A hA p i
    obtain ⟨h₃,h₄⟩ := row_bound A hA ν i
    exact ⟨by dsimp [d]; linarith, by dsimp [d]; linarith⟩
  have hscore (i) : action A p.mass i - ipoScore A ε ν p.mass i = ε*d i := by
    simp only [d, ipoScore, action, ← sum_sub_distrib, mul_sum]
    apply sum_congr rfl
    intro j _
    ring
  obtain ⟨c,hc⟩ := response_log ρ τ (ipoScore A ε ν p.mass)
  rw [hp] at hc
  have hpnt (v : ι → ℝ) (i) :
      v i*action A p.mass i - τ*(v i*(Real.log (v i)-Real.log (ρ.mass i))) =
      ε*(v i*d i) - τ*(v i*(Real.log (v i)-Real.log (p.mass i))) + (τ*c)*v i := by
    rw [hc]
    field_simp
    linear_combination v i * hscore i
  have hv (v : ι → ℝ) (hv : ∑ i, v i = 1) :
      (∑ i, v i * action A p.mass i) - τ*kl v ρ =
      ε*(∑ i, v i*d i)-τ*kl v p+τ*c := by
    have h := sum_congr (s₁ := univ) rfl (fun i _ => hpnt v i)
    simpa only [sum_sub_distrib,sum_add_distrib,← mul_sum,hv,mul_one,kl] using h
  have heq := hv q hq.2
  have hep := hv p.mass p.total
  rw [skew_quadratic A hsk] at hep
  simp [kl] at hep
  have h := mul_le_mul_of_nonneg_left (entropy_bound p d q hq hd (ε/τ)) hτ.le
  have he : τ*((ε/τ)*((∑ i, q i*d i)-(∑ i, p.mass i*d i))-kl q p) =
      gain A ρ τ p.mass q := by unfold gain kl at *; field_simp; linarith
  rw [he] at h
  convert h using 1
  field_simp

end PreferenceLearning
