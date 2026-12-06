import PreferenceLearning.DpoHistory

namespace PreferenceLearning
open Finset Set Metric Manifold Filter
open scoped Topology NNReal

/-- A smooth vector field of at most linear growth has a global trajectory
through each point of a finite-dimensional real normed space. -/
theorem linear_growth_flow {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] (f : E → E) (hs : ContDiff ℝ 1 f) {C : ℝ≥0} (hC : 0 < C)
    (bound : ∀ x, ‖f x‖ ≤ C*(1+‖x‖)) (p : E) :
    ∃ x : ℝ → E, x 0 = p ∧ ∀ t, HasDerivAt x (f (x t)) t := by
  let b := (2*(C:ℝ))⁻¹
  have hb : 0 < b := by dsimp [b]; positivity
  have localFlow (y : E) : ∃ x : ℝ → E, x 0 = y ∧
      IsMIntegralCurveOn (I := 𝓘(ℝ,E)) x f (Ioo (-b) b) := by
    let a : ℝ≥0 := 1+‖y‖₊
    obtain ⟨K,hK⟩ := hs.contDiffOn.exists_lipschitzOnWith (s := closedBall y (a:ℝ))
      (by norm_num) (convex_closedBall _ _) (isCompact_closedBall _ _)
    let z : Icc (-b) b := ⟨0,by constructor <;> linarith⟩
    have H : IsPicardLindelof (fun _ => f) z y a 0 (2*C*a) K := by
      refine IsPicardLindelof.of_time_independent ?_ hK ?_
      · intro x hx
        have d := mem_closedBall_iff_norm.mp hx
        calc ‖f x‖ ≤ C*(1+‖x‖) := bound x
             _ ≤ C*(1+(‖x-y‖+‖y‖)) := by gcongr; exact norm_le_norm_sub_add _ _
             _ ≤ _ := by simp [a] at d ⊢; nlinarith [mul_le_mul_of_nonneg_left d C.coe_nonneg]
      · simp [z,b,a]
        field_simp
        linarith
    obtain ⟨x,h0,hx⟩ := H.exists_eq_forall_mem_Icc_hasDerivWithinAt₀
    exact ⟨x,h0,fun t ht => hasMFDerivWithinAt_iff_hasFDerivWithinAt.mpr
      (((hx t ⟨ht.1.le,ht.2.le⟩).mono Ioo_subset_Icc_self).hasFDerivWithinAt)⟩
  obtain ⟨x,h0,hx⟩ := exists_isMIntegralCurve_of_isMIntegralCurveOn
    (I := 𝓘(ℝ,E)) (v := f) (contMDiff_vectorSpace_iff_contDiff.mpr hs) hb localFlow p
  refine ⟨x,h0,fun t => ?_⟩
  have h := (hasMFDerivAt_iff_hasFDerivAt.mp (hx t)).hasDerivAt
  change HasDerivAt x ((1:ℝ) • f (x t)) t at h
  simpa only [one_smul] using h

variable {ι : Type*} [Fintype ι] [Nonempty ι]

abbrev RewardState (ι : Type*) := (ι → ℝ) × (ι → ℝ)

noncomputable def rlhfField (P : ι → ι → ℝ) (ρ : Pool ι) (τ α : ℝ)
    (sample : (ι → ℝ) → Pool ι) (w : RewardState ι) : RewardState ι :=
  ((-α) • rewardGradient P (sample w.2) w.1,targetLogits ρ τ w.1-w.2)

omit [Nonempty ι] in
theorem reward_gradient_bound (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι) (r : ι → ℝ)
    (i : ι) : |rewardGradient P μ r i| ≤ 4 := by
  have b j : |link (r i-r j)-P i j| ≤ 1 := by
    have pos : 0 < link (r i-r j) := by unfold link; positivity
    have lt : link (r i-r j) < 1 := by
      unfold link; apply (inv_lt_one₀ (by positivity)).mpr; linarith [Real.exp_pos (-(4*(r i-r j)))]
    exact abs_le.mpr ⟨by linarith [hP.lt_one i j],by linarith [hP.pos i j]⟩
  have hsum : |∑ j, μ.mass j*(link (r i-r j)-P i j)| ≤ 1 := calc
    _ ≤ ∑ j, |μ.mass j*(link (r i-r j)-P i j)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, μ.mass j := sum_le_sum fun j _ => by rw [abs_mul,abs_of_pos (μ.positive _)]; nlinarith [mul_le_mul_of_nonneg_left (b j) (μ.positive j).le]
    _ = 1 := μ.total
  have mi : μ.mass i ≤ 1 := μ.total ▸ single_le_sum (fun j _ => (μ.positive j).le) (mem_univ i)
  unfold rewardGradient; rw [abs_mul,abs_of_nonneg (by positivity [μ.positive i])]
  exact (mul_le_mul_of_nonneg_left hsum (by positivity [μ.positive i])).trans (by linarith)

omit [Nonempty ι] in
theorem rlhf_global_flow (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    (τ α : ℝ) (sample : (ι → ℝ) → Pool ι) (hS : ContDiff ℝ 1 (fun x => (sample x).mass))
    (w₀ : RewardState ι) : ∃ w : ℝ → RewardState ι, w 0=w₀ ∧
    ∀ t, HasDerivAt w (rlhfField P ρ τ α sample (w t)) t := by
  have smooth : ContDiff ℝ 1 (rlhfField P ρ τ α sample) := by
    have mass j : ContDiff ℝ 1 (fun w : RewardState ι => (sample w.2).mass j) :=
      (contDiff_pi.mp hS j).comp contDiff_snd
    apply ContDiff.prodMk <;> apply contDiff_pi.mpr <;> intro i
    · change ContDiff ℝ 1 (fun w : RewardState ι => -α*(4*(sample w.2).mass i*
        ∑ j,(sample w.2).mass j*(link (w.1 i-w.1 j)-P i j)))
      unfold link
      fun_prop (disch := intros; positivity)
    · change ContDiff ℝ 1 (fun w : RewardState ι => targetLogits ρ τ w.1 i-w.2 i)
      unfold targetLogits center; fun_prop
  let c := center (fun i => Real.log (ρ.mass i))
  let D : (ι → ℝ) →L[ℝ] (ι → ℝ) := LinearMap.toContinuousLinearMap {
    toFun := fun r => center (fun i => r i/τ)
    map_add' := by intro x y; ext i; simp [center,add_div,sum_add_distrib]; ring
    map_smul' := by intro a x; ext i; simp [center,mul_div_assoc,← mul_sum,mul_sub] }
  have target r : targetLogits ρ τ r = c+D r := by
    ext i; simp [targetLogits,c,D,center,sum_add_distrib,add_div]; ring
  let C : ℝ≥0 := 1 + 4*‖α‖₊+‖c‖₊+‖D‖₊
  apply linear_growth_flow _ smooth (C := C) (by dsimp [C]; positivity) _ w₀
  intro w
  let μ := sample w.2
  have hg := reward_gradient_bound P hP μ w.1
  have b1 : ‖(-α) • rewardGradient P μ w.1‖ ≤ 4*‖α‖ := by
    rw [norm_smul,norm_neg,mul_comm (4:ℝ)]
    exact mul_le_mul_of_nonneg_left ((pi_norm_le_iff_of_nonneg (by norm_num)).mpr hg) (norm_nonneg _)
  have tx : ‖targetLogits ρ τ w.1-w.2‖ ≤ ‖c‖+‖D‖*‖w.1‖+‖w.2‖ := calc
    _ ≤ ‖targetLogits ρ τ w.1‖+‖w.2‖ := norm_sub_le ..
    _ ≤ _ := by rw [target]; linarith [norm_add_le c (D w.1),D.le_opNorm w.1]
  change max _ _ ≤ _
  apply max_le
  · apply b1.trans
    change 4*‖α‖ ≤ (1+4*‖α‖+‖c‖+‖D‖)*(1+‖w‖)
    nlinarith [norm_nonneg c,norm_nonneg D,mul_nonneg (by positivity : 0 ≤ 1+4*‖α‖+‖c‖+‖D‖) (norm_nonneg w)]
  · apply tx.trans
    have h₁ := norm_fst_le w
    have h₂ := norm_snd_le w
    change _ ≤ (1+4*‖α‖+‖c‖+‖D‖)*(1+‖w‖)
    nlinarith [mul_le_mul_of_nonneg_left h₁ (norm_nonneg D),
      mul_nonneg (norm_nonneg c) (norm_nonneg w),mul_nonneg (norm_nonneg α) (norm_nonneg w),
      norm_nonneg α,norm_nonneg c,norm_nonneg D]

end PreferenceLearning
