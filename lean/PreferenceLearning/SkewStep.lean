import PreferenceLearning.DiscreteStability

namespace PreferenceLearning
open Set Metric Filter
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [Nontrivial E]

private theorem opNorm_attained (A : E →L[ℝ] E) : ∃ x : E, ‖x‖=1 ∧ ‖A x‖=‖A‖ := by
  have nonempty : (sphere (0:E) 1).Nonempty := NormedSpace.sphere_nonempty.mpr (by norm_num)
  obtain ⟨u,hu,hm⟩ := (isCompact_sphere (0:E) 1).exists_isMaxOn nonempty A.continuous.norm.continuousOn
  have un : ‖u‖=1 := by simpa using hu
  refine ⟨u,un,le_antisymm (by simpa [un] using A.le_opNorm u) (A.opNorm_le_bound (norm_nonneg _) (fun x => ?_))⟩
  by_cases hx : x=0
  · simp [hx]
  have nx := norm_pos_iff.mpr hx
  have normed : ‖(‖x‖⁻¹:ℝ) • x‖=1 := by simp [norm_smul,nx.ne']
  have le := hm (show (‖x‖⁻¹:ℝ) • x ∈ sphere (0:E) 1 by simpa using normed)
  change ‖A ((‖x‖⁻¹:ℝ) • x)‖ ≤ ‖A u‖ at le
  rw [map_smul,norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr nx),inv_mul_le_iff₀ nx] at le
  simpa [mul_comm] using le

/-- Norm, normality and exact nonlinear thresholds for the balanced damped
derivative aI+bA, where the preference operator is skew-adjoint. -/
theorem skew_step_stability (A : E →L[ℝ] E) (sk : ∀ u v,inner ℝ u (A v)= -inner ℝ (A u) v)
    (a b : ℝ) (F : E → E) (F0 : F 0=0)
    (hd : HasFDerivAt F (a • ContinuousLinearMap.id ℝ E+b • A) 0) :
    (ExponentiallyStableMap F ↔ a^2+(b*‖A‖)^2 < 1) ∧
    (1 < a^2+(b*‖A‖)^2 → UnstableMap F) := by
  let T := a • ContinuousLinearMap.id ℝ E+b • A
  have adj (v : E) : T.adjoint v = a • v-b • A v := by
    apply ext_inner_right ℝ
    intro x
    rw [T.adjoint_inner_left]
    change inner ℝ v (a • x+b • A x) = _
    rw [inner_add_right,inner_sub_left,real_inner_smul_left,real_inner_smul_left,
      real_inner_smul_right,real_inner_smul_right,sk]
    ring
  have orth v : inner ℝ v (A v)=0 := by linarith [sk v v,real_inner_comm v (A v)]
  have sq v : ‖T v‖^2 = a^2*‖v‖^2+b^2*‖A v‖^2 := by
    change ‖a • v+b • A v‖^2=_
    rw [norm_add_sq_real,real_inner_smul_left,real_inner_smul_right,orth,norm_smul,norm_smul]
    simp [mul_pow]
  have normal v : ‖T.adjoint v‖=‖T v‖ := by
    have eqn : ‖T.adjoint v‖^2=‖T v‖^2 := by
      rw [adj,norm_sub_sq_real,real_inner_smul_left,real_inner_smul_right,orth,norm_smul,norm_smul,sq]
      simp [mul_pow]
    nlinarith [norm_nonneg (T.adjoint v),norm_nonneg (T v)]
  obtain ⟨x,hx,ax⟩ := opNorm_attained A
  obtain ⟨y,hy,ty⟩ := opNorm_attained T
  have normEq : ‖T‖^2=a^2+(b*‖A‖)^2 := by
    have low := sq x
    rw [hx,ax] at low
    have xT : ‖T x‖ ≤ ‖T‖ := by simpa [hx] using T.le_opNorm x
    have high := sq y
    rw [hy,ty] at high
    have yA : ‖A y‖ ≤ ‖A‖ := by simpa [hy] using A.le_opNorm y
    nlinarith only [low,high,pow_le_pow_left₀ (norm_nonneg _) xT 2,
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) yA 2) (sq_nonneg b)]
  rw [← normEq,discrete_stable_iff_of_normal T F normal hd F0]
  constructor
  · constructor <;> intro h <;> nlinarith [norm_nonneg T]
  · intro h
    exact discrete_unstable_of_normal T F normal hd F0 (by nlinarith [norm_nonneg T])

end PreferenceLearning
