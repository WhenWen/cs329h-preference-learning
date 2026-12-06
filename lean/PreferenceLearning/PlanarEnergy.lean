import PreferenceLearning.PlanarCirculation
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

end PreferenceLearning.Planar
