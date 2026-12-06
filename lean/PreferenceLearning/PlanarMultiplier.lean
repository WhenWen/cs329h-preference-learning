import PreferenceLearning.PlanarDivergence

namespace PreferenceLearning.Planar

open Set Filter MeasureTheory
open scoped Topology

/-- Signed area of the parallelogram spanned by two planar vectors. -/
def signedArea (u v : Point) : ℝ := u.1 * v.2 - u.2 * v.1

private theorem linear_coordinates (L : Point →L[ℝ] Point) (v : Point) :
    L v = v.1 • L (1,0) + v.2 • L (0,1) := by
  have h : v = v.1 • ((1,0):Point) + v.2 • ((0,1):Point) := by ext <;> simp
  conv_lhs => rw [h,map_add,map_smul,map_smul]

/-- Liouville's formula for any pair of solutions of the planar variational
equation, expressed in the coordinates used for the DPO divergence. -/
theorem variational_area (A : ℝ → Point →L[ℝ] Point) (v w : ℝ → Point)
    (hv : ∀ t, HasDerivAt v (A t (v t)) t) (hw : ∀ t, HasDerivAt w (A t (w t)) t)
    (hA : Continuous (fun t => (A t (1,0)).1 + (A t (0,1)).2)) (T : ℝ) :
    signedArea (v T) (w T) = Real.exp (∫ t in (0:ℝ)..T, (A t (1,0)).1+(A t (0,1)).2) *
      signedArea (v 0) (w 0) := by
  let tr := fun t => (A t (1,0)).1 + (A t (0,1)).2
  let W := fun t => signedArea (v t) (w t)
  have dW (t : ℝ) : HasDerivAt W (tr t * W t) t := by
    have vx : HasDerivAt (fun s => (v s).1) (A t (v t)).1 t := (hv t).fst
    have vy : HasDerivAt (fun s => (v s).2) (A t (v t)).2 t := (hv t).snd
    have wx : HasDerivAt (fun s => (w s).1) (A t (w t)).1 t := (hw t).fst
    have wy : HasDerivAt (fun s => (w s).2) (A t (w t)).2 t := (hw t).snd
    convert (vx.mul wy).sub (vy.mul wx) using 1
    dsimp [tr,W,signedArea]
    rw [linear_coordinates (A t) (v t),linear_coordinates (A t) (w t)]
    simp; ring
  let I := fun t => ∫ u in (0:ℝ)..t, tr u
  have dI (t : ℝ) : HasDerivAt I (tr t) t := intervalIntegral.integral_hasDerivAt_right
    (hA.intervalIntegrable _ _) hA.aestronglyMeasurable.stronglyMeasurableAtFilter hA.continuousAt
  have zero (t : ℝ) : HasDerivAt (fun u => Real.exp (-I u)*W u) 0 t := by
    convert ((dI t).neg.exp.mul (dW t)) using 1
    ring
  have h := is_const_of_deriv_eq_zero (fun t => (zero t).differentiableAt) (fun t => (zero t).deriv) T 0
  change Real.exp (-I T)*W T = Real.exp (-I 0)*W 0 at h
  have h0 : I 0=0 := by simp [I]
  rw [h0,neg_zero,Real.exp_zero,one_mul,Real.exp_neg,←div_eq_inv_mul] at h
  exact ((div_eq_iff (Real.exp_ne_zero _)).mp h).trans (mul_comm ..)

/-- At a closed orbit, projection along the flow onto a transverse section
has the exponential integral of divergence as its linear multiplier. Changing
the return time contributes a multiple of the tangent and leaves the quotient
unchanged. Here `ξ` is the solution of the variational equation with the initial
section tangent. -/
theorem transverse_variation_multiplier (f : Point → Point) (γ ξ : ℝ → Point)
    (hγ : ∀ t, HasDerivAt γ (f (γ t)) t) (hf : ∀ t, ContDiffAt ℝ 1 f (γ t))
    (hξ : ∀ t, HasDerivAt ξ (fderiv ℝ f (γ t) (ξ t)) t) {T : ℝ} (hper : γ T=γ 0)
    (htrans : signedArea (f (γ 0)) (ξ 0) ≠ 0) (dt : ℝ) :
    signedArea (f (γ 0)) (ξ T + dt • f (γ 0)) / signedArea (f (γ 0)) (ξ 0) =
      Real.exp (∫ t in (0:ℝ)..T, divergence f (γ t)) := by
  let A := fun t => fderiv ℝ f (γ t)
  have dtangent (t : ℝ) : HasDerivAt (fun s => f (γ s)) (A t (f (γ t))) t :=
    ((hf t).differentiableAt (by simp)).hasFDerivAt.comp_hasDerivAt t (hγ t)
  have hA : Continuous A := continuous_iff_continuousAt.mpr fun t =>
    ((hf t).continuousAt_fderiv (by simp)).comp (hγ t).continuousAt
  have cont : Continuous (fun t => (A t (1,0)).1 + (A t (0,1)).2) :=
    (hA.clm_apply continuous_const).fst.add (hA.clm_apply continuous_const).snd
  have h := variational_area A _ ξ dtangent hξ cont T
  rw [hper] at h
  apply (div_eq_iff htrans).mpr
  convert h using 1
  dsimp [signedArea]; ring


private theorem section_variation (X : Point → Point) (f : Point → Point) (t : ℝ)
    (hX : ContDiffAt ℝ 2 X (t,0)) (hf : DifferentiableAt ℝ f (X (t,0)))
    (hODE : (fun z => fderiv ℝ X z (1,0)) =ᶠ[𝓝 (t,0)] fun z => f (X z)) :
    HasDerivAt (fun s => fderiv ℝ X (s,0) (0,1))
      (fderiv ℝ f (X (t,0)) (fderiv ℝ X (t,0) (0,1))) t := by
  let B := fderiv ℝ (fderiv ℝ X) (t,0)
  have DB : HasFDerivAt (fderiv ℝ X) B (t,0) :=
    ((hX.fderiv_right (m := 1) (by norm_num)).differentiableAt (by simp)).hasFDerivAt
  have eval (v : Point) := ((ContinuousLinearMap.apply ℝ Point v).hasFDerivAt).comp (t,0) DB
  have line : HasDerivAt (fun s : ℝ => (s,(0:ℝ))) (1,0) t :=
    (hasDerivAt_id t).prodMk (hasDerivAt_const t 0)
  have d := (eval (0,1)).comp_hasDerivAt t line
  change HasDerivAt _ (B (1,0) (0,1)) t at d
  have symm : B (1,0) (0,1) = B (0,1) (1,0) :=
    hX.isSymmSndFDerivAt (by simp) _ _
  have et := eval (1,0)
  have ee := (et.congr_of_eventuallyEq hODE.symm).unique
    (hf.hasFDerivAt.comp (t,0) (hX.differentiableAt (by norm_num)).hasFDerivAt)
  have e := DFunLike.congr_fun ee ((0,1):Point)
  change B (0,1) (1,0) = _ at e
  rw [symm,e] at d
  exact d

/-- The derivative of a smooth local return map on a transverse section equals
the exponential of the divergence integrated along one period. The family
`X (t,s)` solves the ODE for nearby section coordinates `s`, and the identity
`hreturn` describes returning to that very section. -/
theorem section_return_derivative (f : Point → Point) (X : Point → Point)
    (hX : ∀ t : ℝ, ContDiffAt ℝ 2 X (t,0))
    (hf : ∀ t : ℝ, ContDiffAt ℝ 1 f (X (t,0)))
    (hODE : ∀ t : ℝ, (fun z => fderiv ℝ X z (1,0)) =ᶠ[𝓝 (t,0)] fun z => f (X z))
    (time R : ℝ → ℝ) (ht : DifferentiableAt ℝ time 0) (hR : DifferentiableAt ℝ R 0)
    (hR0 : R 0 = 0)
    (hreturn : (fun s => X (time s,s)) =ᶠ[𝓝 0] fun s => X (0,R s))
    (htrans : signedArea (f (X (0,0))) (fderiv ℝ X (0,0) (0,1)) ≠ 0) :
    HasDerivAt R (Real.exp (∫ t in (0:ℝ)..time 0, divergence f (X (t,0)))) 0 := by
  let γ := fun t : ℝ => X (t,0)
  let ξ := fun t : ℝ => fderiv ℝ X (t,0) (0,1)
  let T := time 0
  have dx t := ((hX t).differentiableAt (by norm_num)).hasFDerivAt
  have tangent t : HasDerivAt γ (f (γ t)) t := by
    rw [← (hODE t).eq_of_nhds]
    exact (dx t).comp_hasDerivAt t ((hasDerivAt_id t).prodMk (hasDerivAt_const t 0))
  have dξ t : HasDerivAt ξ (fderiv ℝ f (γ t) (ξ t)) t :=
    section_variation X f t (hX t) ((hf t).differentiableAt (by simp)) (hODE t)
  have periodic : γ T = γ 0 := by simpa only [γ,T,hR0] using hreturn.eq_of_nhds
  have area := transverse_variation_multiplier f γ ξ tangent hf dξ periodic htrans (deriv time 0)
  have right : HasDerivAt (fun s => X (0,R s)) (fderiv ℝ X (0,0) (0,deriv R 0)) 0 := by
    have d := (hasDerivAt_const (0:ℝ) (0:ℝ)).prodMk hR.hasDerivAt
    exact (show HasFDerivAt X (fderiv ℝ X (0,0)) (0,R 0) from by rw [hR0]; exact dx 0).comp_hasDerivAt 0 d
  have left := (dx T).comp_hasDerivAt (f := fun s => (time s,s)) (0:ℝ) (ht.hasDerivAt.prodMk (hasDerivAt_id (0:ℝ)))
  have e := (left.congr_of_eventuallyEq hreturn.symm).unique right
  change fderiv ℝ X (T,0) (deriv time 0,1) = fderiv ℝ X (0,0) (0,deriv R 0) at e
  rw [linear_coordinates _ (deriv time 0,1),linear_coordinates _ (0,deriv R 0)] at e
  simp only [one_smul,zero_smul,zero_add] at e
  rw [(hODE T).eq_of_nhds] at e
  change deriv time 0 • f (γ T) + ξ T = deriv R 0 • ξ 0 at e
  rw [periodic,add_comm] at e
  rw [e] at area
  have factor : signedArea (f (γ 0)) (deriv R 0 • ξ 0) =
      deriv R 0 * signedArea (f (γ 0)) (ξ 0) := by dsimp [signedArea]; ring
  rw [factor,mul_div_cancel_right₀ _ htrans] at area
  exact area ▸ hR.hasDerivAt

end PreferenceLearning.Planar
