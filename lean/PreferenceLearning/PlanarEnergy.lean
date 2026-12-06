import PreferenceLearning.PlanarFlux
import Mathlib.Analysis.Calculus.ParametricIntegral

namespace PreferenceLearning.Planar

open Set Filter MeasureTheory Metric
open scoped Topology

private theorem integral_parameter {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [ProperSpace E]
    (F : E × ℝ → ℝ) (hF : ContDiff ℝ 1 F) (a b : ℝ) (x : E) :
    let D := fun y t => (fderiv ℝ F (y,t)).comp (ContinuousLinearMap.inl ℝ E ℝ)
    HasFDerivAt (fun y => ∫ t in a..b, F (y,t)) (∫ t in a..b, D x t) x := by
  intro D
  have cd : Continuous (fun p : E × ℝ => D p.1 p.2) :=
    (hF.continuous_fderiv (by simp)).clm_comp continuous_const
  have d y t : HasFDerivAt (fun z => F (z,t)) (D y t) y := by
    have pair : HasFDerivAt (fun z : E => (z,t)) (ContinuousLinearMap.inl ℝ E ℝ) y :=
      (hasFDerivAt_id y).prodMk (hasFDerivAt_const t y)
    exact ((hF.differentiable (by simp) (y,t)).hasFDerivAt).comp y pair
  obtain ⟨M,hM⟩ := ((isCompact_closedBall x 1).prod (isCompact_uIcc (a := a) (b := b))).bddAbove_image cd.norm.continuousOn
  apply hasFDerivAt_integral_of_dominated_of_fderiv_le'' (F := fun y t => F (y,t)) (F' := D)
    (bound := fun _ => M) (closedBall_mem_nhds x zero_lt_one)
  · exact .of_forall fun y => (hF.continuous.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
  · exact (hF.continuous.comp (continuous_const.prodMk continuous_id)).intervalIntegrable ..
  · exact (cd.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
  · rw [ae_restrict_iff' measurableSet_uIoc]
    exact .of_forall fun t ht y hy => hM ⟨(y,t),⟨hy,uIoc_subset_uIcc ht⟩,rfl⟩
  · exact intervalIntegrable_const
  · exact .of_forall fun t y _ => d y t

private noncomputable def primitiveR (a : ℝ) (V : Point → ℝ) (p : Point) :=
  ∫ s in a..p.1, V (s,p.2)

private noncomputable def vc (V : Point → ℝ) (p : Point) := fderiv ℝ V p (0,1)

private theorem primitiveR_differentiable (a : ℝ) (V : Point → ℝ) (hV : ContDiff ℝ 1 V) :
    Differentiable ℝ (primitiveR a V) := by
  let F := fun p : Point × ℝ => V (a+(p.1.1-a)*p.2,p.1.2)
  have hF : ContDiff ℝ 1 F := hV.comp (by fun_prop)
  have d : Differentiable ℝ (fun p => ∫ t in (0:ℝ)..1, F (p,t)) :=
    fun p => (integral_parameter F hF 0 1 p).differentiableAt
  have eq : primitiveR a V = fun p : Point => (p.1-a)*(∫ t in (0:ℝ)..1, F (p,t)) := by
    funext p
    have H := intervalIntegral.smul_integral_comp_add_mul (a := (0:ℝ)) (b := 1) (fun s => V (s,p.2)) (p.1-a) a
    simpa [primitiveR,F,smul_eq_mul] using H.symm
  rw [eq]
  exact (differentiable_fst.sub_const a).mul d

private theorem primitiveR_partials (a : ℝ) (V : Point → ℝ) (hV : ContDiff ℝ 1 V) (p : Point) :
    fderiv ℝ (primitiveR a V) p (1,0) = V p ∧
      fderiv ℝ (primitiveR a V) p (0,1) = primitiveR a (vc V) p := by
  obtain ⟨r,c⟩ := p
  let p : Point := (r,c)
  have d : HasFDerivAt (primitiveR a V) (fderiv ℝ (primitiveR a V) p) p := (primitiveR_differentiable a V hV p).hasFDerivAt
  have dr : HasDerivAt (fun t : ℝ => (t,p.2)) (1,0) p.1 :=
    (hasDerivAt_id _).prodMk (hasDerivAt_const _ _)
  have dc : HasDerivAt (fun t : ℝ => (p.1,t)) (0,1) p.2 :=
    (hasDerivAt_const _ _).prodMk (hasDerivAt_id _)
  constructor
  · have h : Continuous (fun s => V (s,p.2)) := hV.continuous.comp (continuous_id.prodMk continuous_const)
    have dd : HasDerivAt (fun t => primitiveR a V (t,p.2)) (fderiv ℝ (primitiveR a V) p (1,0)) p.1 := HasFDerivAt.comp_hasDerivAt (l := primitiveR a V) (f := fun s => (s,p.2)) p.1 d dr
    exact dd.unique (intervalIntegral.integral_hasDerivAt_right
      (h.intervalIntegrable a p.1) h.aestronglyMeasurable.stronglyMeasurableAtFilter h.continuousAt)
  · let F := fun z : ℝ × ℝ => V z.swap
    have cF : ContDiff ℝ 1 F := hV.comp (show ContDiff ℝ 1 (fun z : Point => z.swap) from contDiff_snd.prodMk contDiff_fst)
    let D := fun t => (fderiv ℝ F (p.2,t)).comp (ContinuousLinearMap.inl ℝ ℝ ℝ)
    have h := (integral_parameter F cF a p.1 p.2).hasDerivAt
    have dd : HasDerivAt (fun t => primitiveR a V (p.1,t)) (fderiv ℝ (primitiveR a V) p (0,1)) p.2 := HasFDerivAt.comp_hasDerivAt (l := primitiveR a V) (f := fun s => (p.1,s)) p.2 d dc
    have cmp := dd.unique h
    change _ = (∫ t in a..p.1, D t) (1:ℝ) at cmp
    have cD : Continuous D := ((cF.continuous_fderiv (by simp)).comp
      (continuous_const.prodMk continuous_id)).clm_comp continuous_const
    rw [cmp,ContinuousLinearMap.intervalIntegral_apply (cD.intervalIntegrable ..)]
    apply intervalIntegral.integral_congr
    intro t _
    have df := ((hV.differentiable (by simp) (t,p.2)).hasFDerivAt.comp (p.2,t)
      (ContinuousLinearEquiv.prodComm ℝ ℝ ℝ).toContinuousLinearMap.hasFDerivAt).fderiv
    change fderiv ℝ F (p.2,t) (1,0) = fderiv ℝ V (t,p.2) (0,1)
    rw [show fderiv ℝ F (p.2,t) = _ from df]
    rfl

private theorem primitiveR_cont (a : ℝ) {g : Point → ℝ} (hg : Continuous g) : Continuous (primitiveR a g) :=
  intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
    (f := fun (p : Point) (t : ℝ) => g (t,p.2)) (hg.comp (continuous_snd.prodMk (continuous_snd.comp continuous_fst))) continuous_fst


private theorem d_split (L : Point →L[ℝ] ℝ) (z : Point) :
    L z=z.1*L (1,0)+z.2*L (0,1) := by
  conv_lhs => rw [show z=z.1 • ((1,0):Point)+z.2 • ((0,1):Point) by ext <;> simp,
    map_add,map_smul,map_smul]
  rfl

private theorem primitiveR_smooth (a : ℝ) (V : Point → ℝ) (hV : ContDiff ℝ 1 V) :
    ContDiff ℝ 1 (primitiveR a V) := by
  apply contDiff_one_iff_fderiv.mpr
  refine ⟨primitiveR_differentiable a V hV,?_⟩
  have cV : Continuous (vc V) := (hV.continuous_fderiv (by simp)).clm_apply continuous_const
  have eq : fderiv ℝ (primitiveR a V) = fun p =>
      V p • ContinuousLinearMap.fst ℝ ℝ ℝ + primitiveR a (vc V) p • ContinuousLinearMap.snd ℝ ℝ ℝ := by
    funext p
    apply ContinuousLinearMap.ext
    intro z
    rw [d_split (fderiv ℝ (primitiveR a V) p) z,(primitiveR_partials a V hV p).1,(primitiveR_partials a V hV p).2]
    simp [mul_comm]
  rw [eq]
  exact (hV.continuous.smul continuous_const).add ((primitiveR_cont a cV).smul continuous_const)

/-- In a rectangle, a planar field of negative divergence and strictly ordered
angular velocity has an energy function. Its derivative is strictly negative
whenever that angular velocity is nonzero. The reference radius is continuous
and may be clipped to an endpoint of the rectangle. -/
theorem energy_of_ordered_flux (F : Point → Point) (hF : ContDiff ℝ 1 F)
    {a b l u e : ℝ} (R : ℝ → Icc a b) (hR : Continuous R)
    (divNeg : ∀ z : Point, z.1 ∈ Ioo a b → z.2 ∈ Ioo l u → divergence F z<0)
    (ordered : ∀ z : Point, z.1 ∈ Ioo a b → z.2 ∈ Ioo l u →
      (0<e*(F z).2 → (R z.2:ℝ)<z.1) ∧ (e*(F z).2<0 → z.1<(R z.2:ℝ)))
    (he : e ≠ 0) :
    ∃ E : Point → ℝ, ContDiff ℝ 1 E ∧ ∀ z : Point, z.1 ∈ Ioo a b → z.2 ∈ Ioo l u →
      fderiv ℝ E z (F z) ≤ 0 ∧ ((F z).2 ≠ 0 → fderiv ℝ E z (F z)<0) := by
  let U := fun z => (F z).1
  let V := fun z => (F z).2
  have hU : ContDiff ℝ 1 U := hF.fst
  have hV : ContDiff ℝ 1 V := hF.snd
  let J := primitiveR a V
  let B := fun z => U z + primitiveR a (vc V) z
  have hJ : ContDiff ℝ 1 J := primitiveR_smooth a V hV
  have cB : Continuous B := hU.continuous.add (primitiveR_cont a ((hV.continuous_fderiv (by simp)).clm_apply continuous_const))
  let K := fun c : ℝ => -B ((R c:ℝ),c)
  have cK : Continuous K := (cB.comp ((continuous_subtype_val.comp hR).prodMk continuous_id)).neg
  let I := fun c => ∫ t in (0:ℝ)..c, K t
  have dI (c : ℝ) : HasDerivAt I (K c) c := intervalIntegral.integral_hasDerivAt_right
    (cK.intervalIntegrable ..) cK.aestronglyMeasurable.stronglyMeasurableAtFilter cK.continuousAt
  have hI : ContDiff ℝ 1 I := contDiff_one_iff_deriv.mpr ⟨fun c => (dI c).differentiableAt,
    (show deriv I=K from funext fun c => (dI c).deriv) ▸ cK⟩
  let E := fun z : Point => e*(J z+I z.2)
  refine ⟨E,contDiff_const.mul (hJ.add (hI.comp contDiff_snd)),?_⟩
  intro z hr hc
  have dB (x : ℝ) : HasDerivAt (fun r => B (r,z.2)) (divergence F (x,z.2)) x := by
    have h : Continuous (fun r => vc V (r,z.2)) :=
      ((hV.continuous_fderiv (by simp)).clm_apply continuous_const).comp (continuous_id.prodMk continuous_const)
    have d : HasDerivAt (fun r : ℝ => (r,z.2)) (1,0) x := (hasDerivAt_id x).prodMk (hasDerivAt_const _ _)
    have dF := (hF.differentiable (by simp) (x,z.2)).hasFDerivAt.comp_hasDerivAt x d
    have dU : HasDerivAt (fun r => U (r,z.2)) (fderiv ℝ F (x,z.2) (1,0)).1 x := dF.fst
    have dV : HasDerivAt (fun r => V (x,r)) (fderiv ℝ F (x,z.2) (0,1)).2 z.2 := by
      have t : HasDerivAt (fun r : ℝ => (x,r)) (0,1) z.2 := (hasDerivAt_const _ _).prodMk (hasDerivAt_id _)
      exact ((hF.differentiable (by simp) (x,z.2)).hasFDerivAt.comp_hasDerivAt z.2 t).snd
    have eq : vc V (x,z.2) = (fderiv ℝ F (x,z.2) (0,1)).2 := by
      have q : HasDerivAt (fun r : ℝ => (x,r)) (0,1) z.2 := (hasDerivAt_const _ _).prodMk (hasDerivAt_id _)
      exact ((hV.differentiable (by simp) (x,z.2)).hasFDerivAt.comp_hasDerivAt z.2 q).unique dV
    have hd := intervalIntegral.integral_hasDerivAt_right (h.intervalIntegrable a x)
      h.aestronglyMeasurable.stronglyMeasurableAtFilter h.continuousAt
    change HasDerivAt _ ((fderiv ℝ F (x,z.2) (1,0)).1+(fderiv ℝ F (x,z.2) (0,1)).2) x
    rw [←eq]
    exact dU.add hd
  have dec : StrictAntiOn (fun r => B (r,z.2)) (Icc a b) := strictAntiOn_of_deriv_neg (convex_Icc ..)
    (cB.comp (continuous_id.prodMk continuous_const)).continuousOn (by
      intro t ht
      rw [interior_Icc] at ht
      rw [(dB t).deriv]
      exact divNeg _ ht hc)
  have dJ := d_split (fderiv ℝ J z) (F z)
  rw [(primitiveR_partials a V hV z).1,(primitiveR_partials a V hV z).2] at dJ
  have eq : fderiv ℝ E z (F z) = (e*(F z).2)*(B z-B ((R z.2:ℝ),z.2)) := by
    have dcomp := (dI z.2).hasFDerivAt.comp z (hasFDerivAt_snd (𝕜 := ℝ) (p := z))
    have D := ((hJ.differentiable (by simp) z).hasFDerivAt.add dcomp).const_mul e
    rw [show fderiv ℝ E z = _ from D.fderiv]
    simp only [ContinuousLinearMap.smul_apply,ContinuousLinearMap.add_apply,
      ContinuousLinearMap.comp_apply,ContinuousLinearMap.toSpanSingleton_apply,
      smul_eq_mul,dJ]
    change e*((F z).1*V z + (F z).2*primitiveR a (vc V) z + (F z).2 * K z.2) = _
    dsimp only [K,B,U,V,J] at *
    ring
  rw [eq]
  by_cases hz : (F z).2=0
  · simp [hz]
  have nn := mul_ne_zero he hz
  have neg : (e*(F z).2)*(B z-B ((R z.2:ℝ),z.2))<0 := by
    rcases lt_or_gt_of_ne nn with n|p
    · exact mul_neg_of_neg_of_pos n (sub_pos.mpr (dec (Ioo_subset_Icc_self hr) (R z.2).property ((ordered z hr hc).2 n)))
    · exact mul_neg_of_pos_of_neg p (sub_neg.mpr (dec (R z.2).property (Ioo_subset_Icc_self hr) ((ordered z hr hc).1 p)))
  exact ⟨neg.le,fun _ => neg⟩


/-- Every compact interior rectangle admits a continuously differentiable
Lyapunov function for the original three-item DPO vector field in polar
coordinates. Its orbital derivative is nonpositive everywhere in the rectangle
and strictly negative except on the angular nullcline. -/
theorem exists_rectangular_lyapunov (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β a b l u : ℝ} (hβ : 0<β) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (ha : 0<a) (hab : a<b) (hb : b<1) (hl : 0<l) (hu : u<1) :
    ∃ E : Point → ℝ, ContDiff ℝ 1 E ∧ ∀ z : Point, z.1 ∈ Ioo a b → z.2 ∈ Ioo l u →
      fderiv ℝ E z (polarVelocity (planarFlow P hP ρ β) z) ≤ 0 ∧
      (angularVelocity (planarFlow P hP ρ β) z ≠ 0 →
        fderiv ℝ E z (polarVelocity (planarFlow P hP ρ β) z)<0) := by
  obtain ⟨e,R,F,he,hR,hF,data⟩ := exists_ordered_flux P hP ρ hβ hnBT ha hab hb hl hu
  obtain ⟨E,hE,dE⟩ := energy_of_ordered_flux F hF R hR (fun z hr hc => (data z hr hc).2.1)
    (fun z hr hc => (data z hr hc).2.2) he
  refine ⟨E,hE,fun z hr hc => ?_⟩
  obtain ⟨q,hq,eq⟩ := (data z hr hc).1
  obtain ⟨nonpos,strict⟩ := dE z hr hc
  rw [eq,map_smul,smul_eq_mul] at nonpos strict
  refine ⟨nonpos_of_mul_nonpos_right nonpos hq,fun nz => ?_⟩
  exact neg_of_mul_neg_right (strict (mul_ne_zero hq.ne' nz)) hq.le

end PreferenceLearning.Planar
