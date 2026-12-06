import PreferenceLearning.BalancedSteps

set_option backward.isDefEq.respectTransparency false

namespace PreferenceLearning
open Set Finset
variable {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]

/-- Euclidean projection onto the centered logit subspace. -/
noncomputable def centerProjection : Scores ι →L[ℝ] centeredScores ι :=
  LinearMap.toContinuousLinearMap {
    toFun := fun x => ⟨euclideanScores (center (euclideanScores.symm x)),centered_sum _⟩
    map_add' := by intro x y; apply Subtype.ext; ext i; change center (fun i => x i+y i) i = center x.ofLp i+center y.ofLp i
                   simp [center,sum_add_distrib,add_div]; ring
    map_smul' := by intro c x; apply Subtype.ext; ext i; change center (fun i => c*x i) i=c*center x.ofLp i
                    simp [center,← mul_sum,mul_div_assoc,mul_sub] }

omit [DecidableEq ι] in
private theorem projection_eq (x : Scores ι) (hx : x ∈ centeredScores ι) :
    ((centerProjection x : centeredScores ι) : Scores ι)=x := by
  ext i
  change x i-(∑ j,x j)/(Fintype.card ι : ℝ)=x i
  change ∑ j,x j=0 at hx; rw [hx,zero_div,sub_zero]

omit [DecidableEq ι] in
private theorem projection_contracts (x : Scores ι) : ‖centerProjection x‖ ≤ ‖x‖ := by
  let n : ℝ := Fintype.card ι
  let m := (∑ j,x j)/n
  have hn : n ≠ 0 := by dsimp [n]; exact_mod_cast (Fintype.card_ne_zero : Fintype.card ι ≠ 0)
  have eqn : ∑ j,x j=n*m := by dsimp [m]; field_simp
  have le : ‖((centerProjection x : centeredScores ι) : Scores ι)‖^2 ≤ ‖x‖^2 := by
    rw [EuclideanSpace.real_norm_sq_eq,EuclideanSpace.real_norm_sq_eq]
    change (∑ j,(x j-m)^2) ≤ ∑ j,(x j)^2
    simp only [sub_sq,sum_add_distrib,sum_sub_distrib,← sum_mul,← mul_sum,sum_const,card_univ,nsmul_eq_mul]
    change _-2*(∑ i,x i)*m+n*m^2 ≤ _
    rw [eqn]; nlinarith [mul_nonneg (show 0 ≤ n by dsimp [n]; positivity) (sq_nonneg m)]
  exact le_of_sq_le_sq le (norm_nonneg x)

noncomputable def centeredStep (score : Pool ι → ι → ℝ) (τ η ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1)
    (z : centeredScores ι) := centerProjection (balancedStep score τ η ε h₀ h₁ z)

omit [DecidableEq ι] in
theorem centeredStep_val (score : Pool ι → ι → ℝ) (τ η ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1)
    (z : centeredScores ι) :
    (centeredStep score τ η ε h₀ h₁ z : Scores ι) = balancedStep score τ η ε h₀ h₁ z := by
  apply projection_eq
  let w := euclideanScores.symm z.val
  let b := targetLogits uniformPool τ (score (mix (softmax w) uniformPool ε h₀ h₁))
  change (∑ i,((1-η)*(z.val i)+η*b i))=0
  rw [sum_add_distrib,← mul_sum,← mul_sum,show (∑ i,z.val i)=0 from z.property,
    show (∑ i,b i)=0 from centered_sum _,mul_zero,mul_zero,add_zero]

/-- The balanced discrete stability theorem, for the true centered IPO and DPO
updates and the Euclidean operator norm of the full preference matrix. -/
theorem balanced_discrete_stability [Nontrivial ι] (P : ι → ι → ℝ) (hP : Admissible P)
    (bal : ∀ i,∑ j,(P i j-1/2)=0) (τ η ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    let n : ℝ := Fintype.card ι
    let test := (1-η)^2+(η*(1-ε)*‖(A.toLpLin 2 2).toContinuousLinearMap‖/(n*τ))^2
    ∀ score ∈ ({fun q : Pool ι => action A q.mass,btScore P hP} : Set (Pool ι → ι → ℝ)),
      let F := centeredStep score τ η ε h₀ h₁
      F 0=0 ∧ (ExponentiallyStableMap F ↔ test < 1) ∧ (1 < test → UnstableMap F) := by
  intro A n test score choice F
  let S := centeredScores ι
  let B := (A.toLpLin 2 2).toContinuousLinearMap
  let C : S →L[ℝ] S := centerProjection ∘L B ∘L S.subtypeL
  let proj := centerProjection (ι := ι)
  have sk i j : A j i= -A i j := by dsimp [A]; linarith [hP.reciprocal i j]
  have col i : ∑ j,A j i=0 := by simp only [sk i,sum_neg_distrib,show (∑ j,A i j)=0 from bal i,neg_zero]
  have Btrue (x : Scores ι) i : B x i=∑ j,A i j*x j := rfl
  have Bcent (x : Scores ι) : B x ∈ S := by
    change (∑ i,B x i)=0; simp only [Btrue]; rw [sum_comm]; simp only [← sum_mul,col,zero_mul,sum_const_zero]
  have Cval (x : S) : (C x : Scores ι)=B x := projection_eq _ (Bcent _)
  have shift x : B (proj x)=B x := by
    ext i; rw [Btrue,Btrue]
    change (∑ j,A i j*(x j-(∑ k,x k)/(Fintype.card ι:ℝ)))=_
    simp only [mul_sub,sum_sub_distrib,← sum_mul,show (∑ j,A i j)=0 from bal i,zero_mul,sub_zero]
  have eqnorm : ‖C‖=‖B‖ := by
    apply le_antisymm
    · apply C.opNorm_le_bound (norm_nonneg _); intro x
      change ‖(C x : Scores ι)‖ ≤ _; rw [Cval]; exact B.le_opNorm x
    · apply B.opNorm_le_bound (norm_nonneg _); intro x
      have h := C.le_opNorm (proj x)
      change ‖(C (proj x) : Scores ι)‖ ≤ _ at h
      rw [Cval,shift] at h
      exact h.trans (mul_le_mul_of_nonneg_left (projection_contracts x) (norm_nonneg _))
  have skew u v : inner ℝ u (C v) = -inner ℝ (C u) v := by
    change inner ℝ (u:S) ((C v):S) = _
    change inner ℝ (u.val : Scores ι) ((C v).val) = -inner ℝ ((C u).val) v.val
    rw [Cval,Cval,PiLp.inner_apply,PiLp.inner_apply]
    change (∑ i,B v i*u.val i) = -(∑ i,v.val i*B u i)
    simp only [Btrue,sum_mul,mul_sum,← sum_neg_distrib]
    rw [sum_comm]; apply sum_congr rfl; intro i _; apply sum_congr rfl; intro j _
    rw [sk i j]; ring
  haveI : Nontrivial S := by
    obtain ⟨i,j,hij⟩ := exists_pair_ne ι
    let z : Scores ι := euclideanScores ((Pi.single (M := fun _ : ι => ℝ) i 1)-(Pi.single (M := fun _ : ι => ℝ) j 1))
    have hz : z ∈ S := by change (∑ k,(Pi.single (M := fun _ : ι => ℝ) i 1 k-Pi.single (M := fun _ : ι => ℝ) j 1 k))=0; simp [sum_sub_distrib]
    refine ⟨⟨⟨z,hz⟩,0,?_⟩⟩
    intro eqn
    have hh := congrArg (fun x : S => x.val i) eqn
    change Pi.single (M := fun _ : ι => ℝ) i 1 i-Pi.single (M := fun _ : ι => ℝ) j 1 i=0 at hh
    simp [hij] at hh
  have der := balanced_score_derivatives P hP bal
  have hs : BalancedScoreDerivative A score := by
    rcases choice with h|h
    · exact h ▸ der.1
    · exact (Set.mem_singleton_iff.mp h) ▸ der.2
  let Fraw := balancedStep score τ η ε h₀ h₁
  obtain ⟨f0,df⟩ := balanced_step_jacobian A bal score hs τ η ε h₀ h₁
  have dF := proj.hasFDerivAt.comp (0:S) (df.comp (0:S) S.subtypeL.hasFDerivAt)
  have fixed : F 0=0 := by change proj (Fraw 0)=0; rw [show Fraw 0=0 from f0,map_zero]
  let b := η*(1-ε)/(n*τ)
  have exactD : HasFDerivAt F ((1-η) • ContinuousLinearMap.id ℝ S+b • C) 0 := by
    apply dF.congr_fderiv
    apply ContinuousLinearMap.ext; intro x
    change proj ((1-η) • (x.val : Scores ι)+b • B x)=(1-η) • x+b • C x
    rw [map_add,map_smul,map_smul,show proj x.val=x from Subtype.ext (projection_eq _ x.property)]
    rfl
  obtain ⟨stable,unstable⟩ := skew_step_stability C skew (1-η) b F fixed exactD
  have testEq : test=(1-η)^2+(b*‖C‖)^2 := by rw [eqnorm]; dsimp only [test,b,B,n]; ring
  exact ⟨fixed,testEq ▸ stable,testEq ▸ unstable⟩

end PreferenceLearning
