import PreferenceLearning.PlanarFirstReturn
import PreferenceLearning.SmoothOdeFlow

namespace PreferenceLearning.Planar
open Set Filter Metric MeasureTheory
open scoped Topology ContDiff Manifold NNReal

/-- Localize a smooth vector field to compact support while preserving it
on a neighbourhood of a prescribed compact subset of its open domain. -/
theorem localize_field (f : Point → Point) (U K : Set Point) (hU : IsOpen U)
    (hK : IsCompact K) (inside : K ⊆ U) (hf : ∀ x ∈ U, ContDiffAt ℝ ∞ f x) :
    ∃ F : Point → Point, ContDiff ℝ ∞ F ∧ HasCompactSupport F ∧ F =ᶠ[𝓝ˢ K] f := by
  obtain ⟨L,compactL,closedL,KL,LU⟩ := exists_compact_closed_between hK hU inside
  obtain ⟨b,bOne,bZero,_⟩ := exists_contMDiffMap_one_nhds_of_subset_interior
    (I := 𝓘(ℝ,Point)) (n := ⊤) hK.isClosed KL
  let F := fun x => b x • f x
  have small : HasCompactSupport F := HasCompactSupport.intro compactL fun x hx => by simp [F,bZero x hx]
  have smooth : ContDiff ℝ ∞ F := contDiff_iff_contDiffAt.mpr fun x => by
    by_cases hx : x ∈ L
    · exact b.contMDiff.contDiff.contDiffAt.smul (hf x (LU hx))
    · apply (contDiffAt_const (c := (0:Point))).congr_of_eventuallyEq
      filter_upwards [closedL.isOpen_compl.mem_nhds hx] with y hy
      simp [F,bZero y hy]
  exact ⟨F,smooth,small,bOne.mono fun x hx => by simp [F,hx]⟩

/-- A solution chart parametrized by an affine transverse line. Points across
a fixed time strip around the entire orbit solve the original vector field. -/
def IsOrbitSection (f : Point → Point) (U : Set Point) (γ : ℝ → Point)
    (T : ℝ) (v : Point) (X : Point → Point) : Prop :=
  (∀ t, X (t,0)=γ t) ∧ (∀ s, X (0,s)=γ 0+s • v) ∧
  signedArea (f (γ 0)) v ≠ 0 ∧ ContDiff ℝ ∞ X ∧
  (∀ t s r, X (t,s)=X (0,r) → ∀ h, X (h+t,s)=X (h,r)) ∧
  (∀ t, map X (𝓝 (t,0))=𝓝 (γ t)) ∧
  ∃ a > 0, ∀ s, |s| < a → ∀ t ∈ Icc 0 (T+1),
    X (t,s) ∈ U ∧ HasDerivAt (fun t => X (t,s)) (f (X (t,s))) t

/-- Construct the return on the line through γ(0) in the given direction.
A nonconstant orbit supplies the regularity used to certify transversality. -/
theorem periodic_orbit_first_return_on_segment (f : Point → Point) (U : Set Point) (hU : IsOpen U)
    (hf : ∀ x ∈ U, ContDiffAt ℝ ∞ f x) (γ : ℝ → Point) (inU : ∀ t, γ t ∈ U)
    (dγ : ∀ t, HasDerivAt γ (f (γ t)) t)
    {T : ℝ} (hT : 0 < T) (period : Function.Periodic γ T)
    (first : ∀ t ∈ Ioo 0 T, γ t ≠ γ 0) (v : Point)
    (transverse : f (γ 0) ≠ 0 → signedArea (f (γ 0)) v ≠ 0) :
    ∃ (X : Point → Point) (time R : ℝ → ℝ),
      IsOrbitSection f U γ T v X ∧ IsFirstSectionReturn X T time R ∧
      ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence f (γ t))) 0 := by
  have cont : Continuous γ := continuous_iff_continuousAt.mpr fun t => (dγ t).continuousAt
  have kc : IsCompact (range γ) := by
    rw [← period.image_Icc hT 0]
    exact isCompact_Icc.image cont
  obtain ⟨F,hF,cF,same⟩ := localize_field f U (range γ) hU kc (range_subset_iff.mpr inU) hf
  have germ t : F =ᶠ[𝓝 (γ t)] f := same.filter_mono (nhds_le_nhdsSet (mem_range_self t))
  have dF t : HasDerivAt γ (F (γ t)) t := (germ t).eq_of_nhds.symm ▸ dγ t
  obtain ⟨K,Lip⟩ := ContDiff.lipschitzWith_of_hasCompactSupport cF hF (by simp)
  have uniq (g : ℝ → Point) (d : ∀ t, HasDerivAt g (F (g t)) t) (start : g 0=γ 0) : g=γ :=
    ODE_solution_unique_univ (v := fun _ => F) (s := fun _ => univ)
      (fun _ => Lip.lipschitzOnWith) (fun t => ⟨d t,mem_univ _⟩) (fun t => ⟨dF t,mem_univ _⟩) start
  have velocity : f (γ 0) ≠ 0 := by
    intro zero
    have eq := uniq (fun _ => γ 0) (fun t => by rw [(germ 0).eq_of_nhds,zero]; exact hasDerivAt_const ..) rfl
    exact first (T/2) ⟨half_pos hT,half_lt_self hT⟩ (congrFun eq (T/2)).symm
  let w := f (γ 0)
  have trans : signedArea w v ≠ 0 := transverse velocity
  let line := fun s : ℝ => γ 0+s • v
  let X := fun z : Point => compactFlow F hF cF (line z.2) z.1
  have sm : ContDiff ℝ ∞ X := (compactFlow_smooth F hF cF).comp
    (f := fun z : Point => (z.1,line z.2)) (by dsimp [line]; fun_prop)
  have x0 s : X (0,s)=line s := (compactFlow_spec F hF cF _).1
  have dx t s : HasDerivAt (fun u => X (u,s)) (F (X (t,s))) t := (compactFlow_spec F hF cF (line s)).2 t
  have on t : X (t,0)=γ t := congrFun (uniq (fun u => X (u,0)) (fun t => dx t 0) (by simp [x0,line])) t
  have timePartial (z : Point) : fderiv ℝ X z (1,0)=F (X z) := by
    have h := (sm.differentiable (by simp) z).hasFDerivAt.comp_hasDerivAt z.1
      ((hasDerivAt_id z.1).prodMk (hasDerivAt_const z.1 z.2))
    exact h.unique (dx z.1 z.2)
  have tan : fderiv ℝ X (0,0) (0,1)=v := by
    have h := (sm.differentiable (by simp) (0,0)).hasFDerivAt.comp_hasDerivAt (0:ℝ)
      ((hasDerivAt_const (0:ℝ) (0:ℝ)).prodMk (hasDerivAt_id (0:ℝ)))
    have e : (fun s : ℝ => X (0,s))=line := funext x0
    have hh : HasDerivAt line v 0 := by
      simpa [line] using (((hasDerivAt_id (0:ℝ)).smul_const v).const_add (γ 0))
    exact h.unique (e ▸ hh : HasDerivAt (fun s => X (0,s)) v 0)
  have ode t : (fun z => fderiv ℝ X z (1,0)) =ᶠ[𝓝 (t,0)] fun z => f (X z) := by
    have gs : F =ᶠ[𝓝 (X (t,0))] f := on t ▸ germ t
    filter_upwards [sm.continuous.continuousAt (x := (t,0)) gs] with z hz
    exact (timePartial z).trans hz
  have strip : ∀ᶠ s : ℝ in 𝓝 0, ∀ t ∈ Icc 0 (T+1), X (t,s) ∈ U ∧ F (X (t,s))=f (X (t,s)) := by
    apply isCompact_Icc.eventually_forall_of_forall_eventually
    intro t _
    have cx : ContinuousAt (fun z : Point => X (z.2,z.1)) (0,t) := sm.continuous.continuousAt.comp
      (x := (0,t)) (f := fun z : Point => (z.2,z.1)) (by fun_prop)
    have near : ∀ᶠ p in 𝓝 (γ t), p ∈ U ∧ F p=f p :=
      Filter.Eventually.and (hU.mem_nhds (inU t)) (germ t)
    rw [← on t] at near
    exact cx near
  obtain ⟨a,ha,valid⟩ := Metric.eventually_nhds_iff.mp strip
  have openZero : map X (𝓝 ((0,0):Point)) = 𝓝 (γ 0) := by
    let L := fderiv ℝ X ((0,0):Point)
    have d : HasStrictFDerivAt X L (0,0) := sm.contDiffAt.hasStrictFDerivAt (by simp)
    have inj : Function.Injective L := by
      apply (injective_iff_map_eq_zero L.toLinearMap).mpr
      intro z hz
      have split : z=z.1 • ((1,0):Point)+z.2 • ((0,1):Point) := by ext <;> simp
      have H : z.1 • w+z.2 • v=(0:Point) := by
        change L z=0 at hz
        conv_lhs at hz => rw [split,map_add,map_smul,map_smul]
        have lw : L (1,0)=w := (timePartial (0,0)).trans (by rw [on,(germ 0).eq_of_nhds])
        simpa only [lw,show L (0,1)=v from tan] using hz
      have a := congrArg Prod.fst H
      have b := congrArg Prod.snd H
      change z.1*w.1+z.2*v.1=0 at a
      change z.1*w.2+z.2*v.2=0 at b
      have det : w.1*v.2-w.2*v.1 ≠ 0 := trans
      apply Prod.ext
      · apply (mul_right_inj' det).mp
        change (w.1*v.2-w.2*v.1)*z.1=(w.1*v.2-w.2*v.1)*0
        linear_combination v.2*a-v.1*b
      · apply (mul_right_inj' det).mp
        change (w.1*v.2-w.2*v.1)*z.2=(w.1*v.2-w.2*v.1)*0
        linear_combination w.1*b-w.2*a
    simpa only [on] using d.map_nhds_eq_of_surj (LinearMap.range_eq_top.mpr (LinearMap.surjective_of_injective inj))
  let flow := compactFlow F hF cF
  have law (p : Point) (a b : ℝ) : flow (flow p a) b=flow p (b+a) := by
    have eq := ODE_solution_unique_univ (v := fun _ => F) (s := fun _ => univ)
      (f := flow (flow p a)) (g := fun b => flow p (b+a)) (t₀ := 0)
      (fun _ => Lip.lipschitzOnWith) (fun t => ⟨(compactFlow_spec ..).2 t,mem_univ _⟩)
      (fun t => ⟨by simpa [flow] using ((compactFlow_spec F hF cF p).2 (t+a)).scomp t ((hasDerivAt_id t).add_const a),mem_univ _⟩)
      (by simpa [flow] using (compactFlow_spec F hF cF (flow p a)).1)
    exact congrFun eq b
  have openChart t : map X (𝓝 (t,0))=𝓝 (γ t) := by
    let H : Point ≃ₜ Point := {
      toFun := fun p => flow p t
      invFun := fun p => flow p (-t)
      left_inv := fun p => by change flow (flow p t) (-t)=p; rw [law,neg_add_cancel]; exact (compactFlow_spec ..).1
      right_inv := fun p => by change flow (flow p (-t)) t=p; rw [law,add_neg_cancel]; exact (compactFlow_spec ..).1
      continuous_toFun := (compactFlow_smooth F hF cF).continuous.comp (continuous_const.prodMk continuous_id)
      continuous_invFun := (compactFlow_smooth F hF cF).continuous.comp (continuous_const.prodMk continuous_id) }
    let A := Homeomorph.addRight ((t,0):Point)
    have A0 : A (0,0)=(t,0) := zero_add _
    have eq : X ∘ A=H ∘ X := by
      funext z
      change flow (line (z.2+0)) (z.1+t)=flow (flow (line z.2) z.1) t
      rw [add_zero,law,add_comm]
    rw [← A0,← A.map_nhds_eq,map_map,eq,← map_map,openZero,H.map_nhds_eq]
    congr 1
    change flow (γ 0) t=γ t
    simpa [X,line,flow] using on t
  have sec : IsOrbitSection f U γ T v X := by
    have shift t s r (h : X (t,s)=X (0,r)) : ∀ h, X (h+t,s)=X (h,r) := by
      have eq := ODE_solution_unique_univ (v := fun _ => F) (s := fun _ => univ)
        (f := fun a => X (a+t,s)) (g := fun a => X (a,r)) (t₀ := 0)
        (fun _ => Lip.lipschitzOnWith) (fun a => ⟨by simpa using (dx (a+t) s).scomp a ((hasDerivAt_id a).add_const t),mem_univ _⟩) (fun a => ⟨dx a r,mem_univ _⟩) (by simpa using h)
      exact congrFun eq
    refine ⟨on,x0,trans,sm,shift,openChart,a,ha,fun s hs t ht => ?_⟩
    have hh := valid (y := s) (by simpa [Real.dist_eq] using hs) t ht
    exact ⟨hh.1,hh.2 ▸ dx t s⟩
  have st : signedArea (f (X (0,0))) (fderiv ℝ X (0,0) (0,1)) ≠ 0 := by rw [on,tan]; exact trans
  obtain ⟨time,R,returns,ct,cr,der⟩ := exists_first_section_return f X
    (fun _ => (contDiff_infty.mp sm 2).contDiffAt) (fun t => by rw [on]; exact (hf _ (inU t)).of_le (by simp))
    ode hT (by rw [on,on]; simpa using period 0) (fun t ht => by rw [on,on]; exact first t ht) st
  exact ⟨X,time,R,sec,returns,ct,cr,by simpa only [on] using der⟩

/-- A regular prime closed trajectory of any smooth field on an open planar
domain admits a genuine local first return. The initial section, neighbouring
solutions, time, and return coordinate are all constructed from the ODE. -/
theorem periodic_orbit_first_return (f : Point → Point) (U : Set Point) (hU : IsOpen U)
    (hf : ∀ x ∈ U, ContDiffAt ℝ ∞ f x) (γ : ℝ → Point) (inU : ∀ t, γ t ∈ U)
    (dγ : ∀ t, HasDerivAt γ (f (γ t)) t)
    {T : ℝ} (hT : 0 < T) (period : Function.Periodic γ T)
    (first : ∀ t ∈ Ioo 0 T, γ t ≠ γ 0) :
    ∃ (v : Point) (X : Point → Point) (time R : ℝ → ℝ),
      IsOrbitSection f U γ T v X ∧ IsFirstSectionReturn X T time R ∧
      ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence f (γ t))) 0 := by
  let w := f (γ 0)
  let v := (-w.2,w.1)
  have trans (velocity : w ≠ 0) : signedArea w v ≠ 0 := by
    change w.1*w.1-w.2*(-w.2) ≠ 0
    have hn : w.1 ≠ 0 ∨ w.2 ≠ 0 := by
      by_contra! h; exact velocity (Prod.ext h.1 h.2)
    rcases hn with h|h <;> nlinarith [sq_pos_of_ne_zero h,sq_nonneg w.1,sq_nonneg w.2]
  exact ⟨v,periodic_orbit_first_return_on_segment f U hU hf γ inU dγ hT period first v trans⟩

/-- The actual three-option DPO field admits the transverse return with its
divergence multiplier about every prime periodic interior trajectory. -/
theorem dpo_periodic_first_return (P : Items → Items → ℝ) (hP : Admissible P)
    (ρ : Pool Items) (β : ℝ) (γ : ℝ → Point) (inU : ∀ t, γ t ∈ triangle)
    (dγ : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t) {T : ℝ}
    (hT : 0 < T) (period : Function.Periodic γ T) (first : ∀ t ∈ Ioo 0 T, γ t ≠ γ 0) :
    ∃ (v : Point) (X : Point → Point) (time R : ℝ → ℝ),
      IsOrbitSection (planarFlow P hP ρ β) triangle γ T v X ∧ IsFirstSectionReturn X T time R ∧
      ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence (planarFlow P hP ρ β) (γ t))) 0 := by
  apply periodic_orbit_first_return _ _ _ _ _ inU dγ hT period first
  · apply IsOpen.inter (isOpen_lt continuous_const continuous_fst)
    exact (isOpen_lt continuous_const continuous_snd).inter
      (isOpen_lt continuous_const (continuous_const.sub continuous_fst |>.sub continuous_snd))
  · intro x hx
    have cz : ContDiff ℝ ∞ (planarZ ρ β) := by unfold planarZ; fun_prop
    have hz (w : Point) : 0 < planarZ ρ β w := by unfold planarZ; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]
    have cq : ContDiff ℝ ∞ (policyPair ρ β) := by unfold policyPair; fun_prop (disch := intro w; exact (hz w).ne')
    exact (cq.contDiffAt.comp x (toReward_smooth P hP hx)).sub contDiffAt_id

end PreferenceLearning.Planar
