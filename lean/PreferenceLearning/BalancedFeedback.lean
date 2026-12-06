import PreferenceLearning.FitCalculus
import PreferenceLearning.Stability

namespace PreferenceLearning
open Finset
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The uniform policy is represented by zero logits. -/
noncomputable def uniformPool : Pool ι := softmax 0

theorem uniform_mass (i : ι) : (uniformPool : Pool ι).mass i = 1/(Fintype.card ι : ℝ) := by
  simp [uniformPool,softmax]

/-- Directional derivative of the actual mixed-sampling RLHF vector field at the
uniform equilibrium, on centered reward and logit perturbations. -/
theorem balanced_rlhf_derivative (P : ι → ι → ℝ)
    (bal : ∀ i, ∑ j, (P i j-1/2)=0) (α τ ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1)
    (v y : ι → ℝ) (hv : ∑ j,v j=0) (hy : ∑ j,y j=0) (i : ι) :
    let n : ℝ := Fintype.card ι
    let μ := fun t : ℝ => mix (softmax (t • y)) uniformPool ε h₀ h₁
    let A := fun i j => P i j-1/2
    HasDerivAt (fun t : ℝ => -α*rewardGradient P (μ t) (t • v) i)
      (-(4*α/n)*v i+(4*α/n)*(1-ε)/n*action A y i) 0 ∧
    HasDerivAt (fun t : ℝ => targetLogits uniformPool τ (t • v) i-(t • y) i)
      (v i/τ-y i) 0 := by
  intro n μ A
  have hn : n ≠ 0 := by dsimp [n]; exact_mod_cast (Fintype.card_ne_zero : Fintype.card ι ≠ 0)
  have d (z : ι → ℝ) j : HasDerivAt (fun t : ℝ => (t • z) j) (z j) 0 := by
    simpa using (hasDerivAt_id (0:ℝ)).mul_const (z j)
  have dZ := HasDerivAt.fun_sum (u := univ) fun j _ => (d y j).exp
  have dp (j) : HasDerivAt (fun t : ℝ => (softmax (t • y)).mass j) (y j/n) 0 := by
    have h := ((d y j).exp).div dZ (by simp)
    convert h using 1
    simp [hy,n]; field_simp
  have dm (j) : HasDerivAt (fun t : ℝ => (μ t).mass j) ((1-ε)*y j/n) 0 := by
    convert ((dp j).const_mul (1-ε)).add_const (ε*uniformPool.mass j) using 1; ring
  have m0 j : (μ 0).mass j=1/n := by
    simp [μ,mix,uniformPool,softmax,n]
    ring
  have hl0 : link 0=1/2 := by norm_num [link]
  have dl j := ((link_derivative (((0:ℝ) • v) i-((0:ℝ) • v) j)).comp 0
    ((d v i).sub (d v j))).sub_const (P i j)
  have ds := HasDerivAt.fun_sum (u := univ) fun j _ => (dm j).mul (dl j)
  have dg := (((dm i).const_mul 4).mul ds).const_mul (-α)
  have B : (∑ j, 1/n*(1/2-P i j))=0 := by
    rw [← mul_sum,show (∑ j, (1/2-P i j)) = -(∑ j, (P i j-1/2)) by
      rw [← sum_neg_distrib]; apply sum_congr rfl; intros; ring,bal]
    ring
  have G : (∑ j, ((1-ε)*y j/n*(1/2-P i j)+1/n*(v i-v j))) =
      -(1-ε)/n*action A y i+v i := by
    simp only [sum_add_distrib]
    have e j : (1-ε)*y j/n*(1/2-P i j) = (-(1-ε)/n)*(A i j*y j) := by dsimp [A]; ring
    simp only [e,← mul_sum,action,mul_sub,sum_sub_distrib,hv,sum_const,card_univ,nsmul_eq_mul]
    dsimp [n] at *
    field_simp
    ring
  constructor
  · convert dg using 1
    simp only [Pi.mul_apply,Pi.sub_apply,Function.comp_apply,zero_smul,Pi.zero_apply,sub_self,hl0,sub_self,pow_two,mul_zero,sub_zero,one_mul,
      m0,B,mul_zero,zero_add,G]
    ring
  · have coordinate j := (hasDerivAt_const (0:ℝ) (Real.log ((uniformPool : Pool ι).mass j))).add ((d v j).div_const τ)
    have avg := (HasDerivAt.fun_sum (u := univ) fun j _ => coordinate j).div_const n
    convert (((coordinate i).sub avg).sub (d y i)) using 1
    simp [← sum_div,hv]

/-- The complexified two-dimensional reward/logit block on a preference mode
has a growing eigenvalue exactly at the paper's mixed-sampling threshold. -/
theorem mixed_mode_growth {u τ : ℝ} (hu : 0 < u) (hτ : τ ≠ 0) (ω ε : ℝ) :
    (∃ z r x : ℂ, 0 < z.re ∧ (r ≠ 0 ∨ x ≠ 0) ∧
      z*r = -u*r + Complex.I*(u*((1-ε)*ω)*τ : ℝ)*x ∧ z*x=r/τ-x) ↔
      u+2+1/u < ((1-ε)*ω)^2 := by
  rw [← growing_mode_iff hu]
  constructor
  · rintro ⟨z,r,x,hz,hn,hr,hx⟩
    have hτ' : (τ:ℂ) ≠ 0 := by exact_mod_cast hτ
    have hh : r = (z+1)*x*τ := by field_simp [hτ'] at hx; linear_combination -hx
    have nx : x ≠ 0 := by rintro rfl; simp [hh] at hn
    refine ⟨z,?_,hz⟩
    unfold IsModeRoot
    push_cast at hr ⊢
    rw [hh] at hr
    apply mul_right_cancel₀ (mul_ne_zero nx hτ')
    linear_combination hr
  · rintro ⟨z,h,hz⟩
    refine ⟨z,(z+1)*τ,1,hz,Or.inr one_ne_zero,?_,?_⟩
    · unfold IsModeRoot at h
      push_cast at h ⊢
      linear_combination (τ:ℂ)*h
    · have ht : (τ:ℂ) ≠ 0 := by exact_mod_cast hτ
      field_simp
      ring

omit [Nonempty ι] in
/-- Restrict the full complexified Jacobian to the span of a preference
eigenvector. The angular frequency in the scalar block is β/(n τ). -/
theorem balanced_mode_restriction (A : Matrix ι ι ℂ) (q : ι → ℂ) {β : ℝ}
    (hq : q ≠ 0) (he : A.mulVec q = (Complex.I*β) • q)
    {n τ : ℝ} (hn : n ≠ 0) (hτ : τ ≠ 0) (u ε : ℝ) (z r x : ℂ) :
    (∀ i, z*(r*q i) = -u*(r*q i)+(u*(1-ε)/n:ℝ)*A.mulVec (x • q) i ∧
      z*(x*q i)=(r*q i)/τ-x*q i) ↔
    z*r = -u*r+Complex.I*(u*((1-ε)*(β/(n*τ)))*τ:ℝ)*x ∧ z*x=r/τ-x := by
  have cf : (Complex.I*(u*((1-ε)*(β/(n*τ)))*τ:ℝ))*x =
      (u*(1-ε)/n:ℝ)*(x*(Complex.I*β)) := by
    have nt : (τ:ℂ) ≠ 0 := by exact_mod_cast hτ
    have nn : (n:ℂ) ≠ 0 := by exact_mod_cast hn
    push_cast
    field_simp [nt,nn]
  rw [cf]
  simp only [Matrix.mulVec_smul,he,Pi.smul_apply,smul_eq_mul]
  constructor
  · intro h
    obtain ⟨i,hi⟩ : ∃ i, q i ≠ 0 := by simpa [funext_iff] using hq
    constructor <;> apply mul_right_cancel₀ hi
    · linear_combination (h i).1
    · linear_combination (h i).2
  · rintro ⟨hr,hx⟩ i
    constructor
    · linear_combination q i * hr
    · linear_combination q i * hx

omit [Nonempty ι] in
/-- Real and imaginary parts of a preference eigenmode bound its angular
frequency by the real Euclidean operator norm. -/
theorem preference_frequency_bound [DecidableEq ι] (A : Matrix ι ι ℝ)
    (x y : EuclideanSpace ℝ ι) {β : ℝ} (hne : x ≠ 0 ∨ y ≠ 0)
    (hx : (A.toLpLin 2 2) x = (-β) • y) (hy : (A.toLpLin 2 2) y = β • x) :
    |β| ≤ ‖(A.toLpLin 2 2).toContinuousLinearMap‖ := by
  let L := (A.toLpLin 2 2).toContinuousLinearMap
  have ex := L.le_opNorm x
  have ey := L.le_opNorm y
  change ‖(A.toLpLin 2 2) x‖ ≤ ‖L‖*‖x‖ at ex
  change ‖(A.toLpLin 2 2) y‖ ≤ ‖L‖*‖y‖ at ey
  rw [hx,norm_smul,Real.norm_eq_abs,abs_neg] at ex
  rw [hy,norm_smul,Real.norm_eq_abs] at ey
  have hp : 0 < ‖x‖+‖y‖ := by rcases hne with h|h <;> positivity
  apply le_of_mul_le_mul_right _ hp
  nlinarith [ex,ey]

/-- Positive reward rates admitting a growing root on a preference mode. -/
def rewardSpeedWindow (ω ε : ℝ) : Set ℝ :=
  {u | 0 < u ∧ ∃ z, IsModeRoot u ((1-ε)*ω) z ∧ 0 < z.re}

theorem mixed_window_nested (ω : ℝ) {ε δ : ℝ} (hεδ : ε ≤ δ) (hδ : δ ≤ 1) :
    rewardSpeedWindow ω δ ⊆ rewardSpeedWindow ω ε := by
  rintro u ⟨hu,h⟩
  refine ⟨hu,(growing_mode_iff hu).mpr (((growing_mode_iff hu).mp h).trans_le ?_)⟩
  rw [mul_pow,mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by linarith) (by linarith) 2) (sq_nonneg ω)

/-- For every actual preference eigenmode, the mixed growing-mode window is
empty at the operator-norm threshold, including equality. -/
theorem mixed_window_empty [DecidableEq ι] (A : Matrix ι ι ℝ)
    (x y : EuclideanSpace ℝ ι) {β τ ε : ℝ} (hτ : 0 < τ) (hε : ε ≤ 1)
    (hne : x ≠ 0 ∨ y ≠ 0) (hx : (A.toLpLin 2 2) x = (-β) • y)
    (hy : (A.toLpLin 2 2) y = β • x)
    (h : (1-ε)*(‖(A.toLpLin 2 2).toContinuousLinearMap‖/((Fintype.card ι:ℝ)*τ)) ≤ 2) :
    rewardSpeedWindow (β/((Fintype.card ι:ℝ)*τ)) ε = ∅ := by
  let d := (Fintype.card ι:ℝ)*τ
  have hd : 0 < d := by dsimp [d]; positivity
  have le := preference_frequency_bound A x y hne hx hy
  have hl : |(1-ε)*(β/d)| ≤ 2 := by
    rw [abs_mul,abs_of_nonneg (sub_nonneg.mpr hε),abs_div,abs_of_pos hd]
    exact (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right le hd.le) (sub_nonneg.mpr hε)).trans h
  apply Set.eq_empty_iff_forall_notMem.mpr
  rintro u ⟨hu,hg⟩
  have H := (growing_mode_iff hu).mp hg
  have H' : u+2+1/u < |(1-ε)*(β/d)|^2 := by rwa [sq_abs]
  exact (not_lt_of_ge hl) ((instability_window_nonempty (abs_nonneg _)).mp ⟨u,hu,H'⟩)

end PreferenceLearning
