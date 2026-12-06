import PreferenceLearning.WeakFeedback

namespace PreferenceLearning
open Set Finset
variable {ι : Type*} [Fintype ι] [Nonempty ι]

abbrev Scores (ι : Type*) [Fintype ι] := EuclideanSpace ℝ ι

noncomputable def euclideanScores : (ι → ℝ) ≃L[ℝ] Scores ι :=
  (PiLp.continuousLinearEquiv 2 ℝ (fun _ : ι => ℝ)).symm

def centeredScores (ι : Type*) [Fintype ι] : Submodule ℝ (Scores ι) where
  carrier := {x | ∑ i,x i=0}
  zero_mem' := by simp
  add_mem' {x y} hx hy := by change (∑ i,(x i+y i))=0; rw [sum_add_distrib,hx,hy,add_zero]
  smul_mem' c x hx := by change (∑ i,c*x i)=0; rw [← mul_sum,hx,mul_zero]

/-- Current-policy reward gradient in perturbation coordinates around (s,X). -/
noncomputable def currentGradient (P : ι → ι → ℝ) (s X : ι → ℝ) (z : Scores ι × Scores ι) : Scores ι :=
  euclideanScores (rewardGradient P (softmax (X+euclideanScores.symm z.2)) (s+euclideanScores.symm z.1))

private theorem current_smooth (P : ι → ι → ℝ) (s X : ι → ℝ) : ContDiff ℝ 1 (currentGradient P s X) := by
  let F := fun z : Scores ι × Scores ι => rewardGradient P (softmax (X+euclideanScores.symm z.2)) (s+euclideanScores.symm z.1)
  have hF : ContDiff ℝ 1 F := by
    apply contDiff_pi.mpr
    intro i
    dsimp [F,rewardGradient,softmax,link]
    fun_prop (disch := intros; positivity)
  exact (euclideanScores (ι := ι)).contDiff.comp hF

theorem centered_sum (v : ι → ℝ) : ∑ j,center v j=0 := by
  have hn : (Fintype.card ι:ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp [center,sum_sub_distrib,nsmul_eq_mul]; field_simp; ring

/-- The weak-feedback theorem for the actual on-policy RLHF flow. Here h is a
positive Rayleigh lower bound for the reward Hessian on centered vectors, and
the feedback norm is the Euclidean operator norm restricted to centered logits. -/
theorem rlhf_weak_feedback (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    {τ α h : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hh : 0 < h) (s : ι → ℝ)
    (hs : ∑ i,s i=0) (fit : IsFit P (softmax (targetLogits ρ τ s)) s) :
    let X := targetLogits ρ τ s
    let J := fderiv ℝ (currentGradient P s X) 0
    let H := J ∘L ContinuousLinearMap.inl ℝ (Scores ι) (Scores ι)
    let K := J ∘L ContinuousLinearMap.inr ℝ (Scores ι) (Scores ι)
    (∀ v ∈ centeredScores ι, h*‖v‖^2 ≤ inner ℝ v (H v)) →
    (∃ κ ≥ 0, κ < τ*h ∧ ∀ y ∈ centeredScores ι, ‖K y‖ ≤ κ*‖y‖) →
    let V := fun w : RewardState ι => ‖euclideanScores (w.1-s)‖^2+
      (α*τ^2*h)*‖euclideanScores (w.2-X)‖^2
    ∃ δ > 0, ∃ rate > 0, ∀ w₀ : RewardState ι,
      (∑ i,w₀.1 i)=0 → (∑ i,w₀.2 i)=0 → V w₀ < δ →
      (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (rlhfField P ρ τ α softmax (w t)) t) ∧
      ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (rlhfField P ρ τ α softmax (w t)) t) →
      ∀ t ≥ 0,V (w t) ≤ Real.exp (-rate*t)*V w₀ := by
  intro X J H K pos gain V
  let G := currentGradient P s X
  have G0 : G 0=0 := by
    simp [G,currentGradient,X,funext (gradient_zero_iff.mpr fit)]; rfl
  obtain ⟨κ,hκ,gain,fb⟩ := gain
  obtain ⟨δ,hδ,rate,hr,dec⟩ := weak_feedback_decay G ((current_smooth P s X).differentiable (by norm_num) 0)
    G0 (centeredScores ι : Set (Scores ι)) hα hτ hh hκ gain pos fb
  refine ⟨δ,hδ,rate,hr,fun w₀ cr cx init => ⟨rlhf_global_flow P hP ρ τ α _ ?_ w₀,?_⟩⟩
  · unfold softmax
    fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  intro w start dw t ht
  let z := fun u => (euclideanScores ((w u).1-s),euclideanScores ((w u).2-X))
  have rc u : ∑ i,(w u).1 i=0 := by
    have der a : HasDerivAt (fun v => ∑ i,(w v).1 i) 0 a := by
      convert HasDerivAt.fun_sum (u := univ) (fun i _ => hasDerivAt_pi.mp (dw a).fst i) using 1
      change 0=∑ i,-α*rewardGradient P _ _ i
      rw [← mul_sum,reward_gradient_sum _ hP,mul_zero]
    have eqn := is_const_of_deriv_eq_zero (fun t => (der t).differentiableAt) (fun t => (der t).deriv) u 0
    simpa [start,cr] using eqn
  have xc u : ∑ i,(w u).2 i=0 := by
    have der a : HasDerivAt (fun v => ∑ i,(w v).2 i) (-(∑ i,(w a).2 i)) a := by
      convert HasDerivAt.fun_sum (u := univ) (fun i _ => hasDerivAt_pi.mp (dw a).snd i) using 1
      change _ = ∑ i,(targetLogits ρ τ (w a).1 i-(w a).2 i)
      rw [sum_sub_distrib,show (∑ i,targetLogits ρ τ (w a).1 i)=0 from centered_sum _,zero_sub]
    have zero a : HasDerivAt (fun v => Real.exp v*(∑ i,(w v).2 i)) 0 a := by
      convert (Real.hasDerivAt_exp a).mul (der a) using 1; ring
    have eqn := is_const_of_deriv_eq_zero (fun t => (zero t).differentiableAt) (fun t => (zero t).deriv) u 0
    simpa [start,cx,(Real.exp_ne_zero _)] using eqn
  have inside u (_ : 0 ≤ u) : (z u).1 ∈ centeredScores ι ∧ (z u).2 ∈ centeredScores ι := by
    change (∑ i,((w u).1 i-s i))=0 ∧ (∑ i,((w u).2 i-X i))=0
    simp [sum_sub_distrib,rc,xc,hs,show (∑ i,X i)=0 from centered_sum _]
  have zd u (_ : 0 ≤ u) : HasDerivAt z ((-α) • G (z u),τ⁻¹ • (z u).1-(z u).2) u := by
    apply HasDerivAt.prodMk
    · convert euclideanScores.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt u ((dw u).fst.sub_const s) using 1
      change (-α) • euclideanScores _ = euclideanScores ((-α) • _)
      rw [map_smul]
      simp [z]
    · convert euclideanScores.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt u ((dw u).snd.sub_const X) using 1
      change τ⁻¹ • euclideanScores _-euclideanScores _ = euclideanScores _
      rw [← map_smul,← map_sub]
      congr 1; ext i
      change τ⁻¹*((w u).1 i-s i)-((w u).2 i-X i) = targetLogits ρ τ (w u).1 i-(w u).2 i
      have he : targetLogits ρ τ (w u).1 i-X i=((w u).1 i-s i)/τ := by
        simp [X,targetLogits,center,sum_add_distrib,← sum_div,rc,hs,sub_div]
      rw [div_eq_inv_mul] at he
      linarith
  have proof := dec z inside zd (by change V (w 0)<δ; rwa [start]) t ht
  change V (w t) ≤ Real.exp (-rate*t)*V (w 0) at proof
  rwa [start] at proof

end PreferenceLearning
