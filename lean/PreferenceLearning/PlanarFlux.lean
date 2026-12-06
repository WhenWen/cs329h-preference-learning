import PreferenceLearning.PlanarCirculation

namespace PreferenceLearning.Planar
open Set Filter MeasureTheory
open scoped Topology

def radialVelocity (f : Point → Point) (z : Point) :=
  let v := f (polar z.2 z.1)
  v.1+v.2

noncomputable def angularVelocity (f : Point → Point) (z : Point) :=
  let v := f (polar z.2 z.1)
  (v.2-z.2*(v.1+v.2))/z.1

noncomputable def polarVelocity (f : Point → Point) (z : Point) : Point :=
  (radialVelocity f z,angularVelocity f z)

theorem angularVelocity_signal (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    (β : ℝ) (z : Point) (hr : 0<z.1) :
    ∃ v>0, angularVelocity (planarFlow P hP ρ β) z = v*angularSignal P hP ρ β z.2 z.1 := by
  let w := toReward P hP (polar z.2 z.1)
  have hz : 0<planarZ ρ β w := by unfold planarZ; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]
  refine ⟨Real.exp (w.1/β)/(planarZ ρ β w*z.1), div_pos (Real.exp_pos _) (mul_pos hz hr), ?_⟩
  change ((ρ.mass 1*Real.exp (w.2/β)/planarZ ρ β w-z.1*z.2) - z.2*(
    (ρ.mass 0*Real.exp (w.1/β)/planarZ ρ β w -z.1*(1-z.2))+
    (ρ.mass 1*Real.exp (w.2/β)/planarZ ρ β w-z.1*z.2)))/z.1 =
    _*((1-z.2)*ρ.mass 1*Real.exp ((w.2-w.1)/β)-z.2*ρ.mass 0)
  rw [sub_div w.2 w.1 β,Real.exp_sub]
  field_simp [hr.ne',hz.ne',Real.exp_ne_zero]
  ring

theorem angularVelocity_eq_zero_iff (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    (β : ℝ) (z : Point) (hr : 0<z.1) :
    angularVelocity (planarFlow P hP ρ β) z=0 ↔ angularSignal P hP ρ β z.2 z.1=0 := by
  obtain ⟨v,hv,e⟩ := angularVelocity_signal P hP ρ β z hr
  simp [e,hv.ne']

private def chartToPool (z : Point) := polar z.2 z.1

private theorem dchart (p d : Point) :
    fderiv ℝ chartToPool p d = (d.1*(1-p.2)-p.1*d.2,d.1*p.2+p.1*d.2) := by
  have hs : Differentiable ℝ chartToPool := by unfold chartToPool polar; fun_prop
  let t := fun u : ℝ => p+u • d
  have dt : HasDerivAt t d 0 := by simpa [t] using (((hasDerivAt_id (0:ℝ)).smul_const d).const_add p)
  have e : t 0=p := by simp [t]
  have h := (show HasFDerivAt chartToPool (fderiv ℝ chartToPool p) (t 0) from by rw [e]; exact (hs p).hasFDerivAt).comp_hasDerivAt 0 dt
  have dx : HasDerivAt (fun u => (t u).1) d.1 0 := dt.fst
  have dy : HasDerivAt (fun u => (t u).2) d.2 0 := dt.snd
  have h' := (dx.mul ((hasDerivAt_const (0:ℝ) (1:ℝ)).sub dy)).prodMk (dx.mul dy)
  have eq := h.unique h'
  simpa only [Pi.sub_apply,e,zero_sub,mul_neg,sub_eq_add_neg,zero_add] using eq

private theorem linear_split (L : Point →L[ℝ] Point) (v : Point) :
    L v = v.1 • L (1,0)+v.2 • L (0,1) := by
  have h : v = v.1 • ((1,0):Point)+v.2 • ((0,1):Point) := by ext <;> simp
  conv_lhs => rw [h,map_add,map_smul,map_smul]

private theorem scalar_split (L : Point →L[ℝ] ℝ) (v : Point) :
    L v=v.1*L (1,0)+v.2*L (0,1) := by
  have h : v=v.1 • ((1,0):Point)+v.2 • ((0,1):Point) := by ext <;> simp
  conv_lhs => rw [h,map_add,map_smul,map_smul]
  rfl

private theorem chart_velocity (f : Point → Point) (p : Point) (hp : p.1 ≠ 0) :
    fderiv ℝ chartToPool p (polarVelocity f p) = f (chartToPool p) := by
  rw [dchart]; ext <;> dsimp [polarVelocity,radialVelocity,angularVelocity,chartToPool] <;> field_simp [hp] <;> ring

/-- Coordinate divergence of the flux weighted by the chart Jacobian and an
arbitrary differentiable positive density. -/
private theorem flux_divergence (f : Point → Point) (w : Point → ℝ) (p : Point) (hr : p.1 ≠ 0)
    (hf : DifferentiableAt ℝ f (chartToPool p)) (hw : DifferentiableAt ℝ w p) :
    divergence (fun z => (z.1*w z) • polarVelocity f z) p =
    p.1*(w p*divergence f (chartToPool p) + fderiv ℝ w p (polarVelocity f p)) := by
  let L := fderiv ℝ f (chartToPool p)
  let X := L (1,0)
  let Y := L (0,1)
  let F := fun z => f (chartToPool z)
  let S := fun z => (F z).1+(F z).2
  have chartDiff : Differentiable ℝ chartToPool := by unfold chartToPool polar; fun_prop
  have diff : HasFDerivAt F (L.comp (fderiv ℝ chartToPool p)) p := hf.hasFDerivAt.comp p (chartDiff p).hasFDerivAt
  have along (d : Point) :
      let t := fun u : ℝ => p+u • d
      HasDerivAt (fun u => F (t u)) (L (fderiv ℝ chartToPool p d)) 0 ∧
      HasDerivAt (fun u => w (t u)) (fderiv ℝ w p d) 0 ∧ HasDerivAt t d 0 := by
    intro t
    have dt : HasDerivAt t d 0 := by simpa [t] using (((hasDerivAt_id (0:ℝ)).smul_const d).const_add p)
    have e : t 0=p := by simp [t]
    exact ⟨(show HasFDerivAt F (L.comp (fderiv ℝ chartToPool p)) (t 0) from by rw [e]; exact diff).comp_hasDerivAt 0 dt,
      (show HasFDerivAt w _ (t 0) from by rw [e]; exact hw.hasFDerivAt).comp_hasDerivAt 0 dt,dt⟩
  let G := fun z => (z.1*w z) • polarVelocity f z
  have dG : DifferentiableAt ℝ G p := by
    have hF : DifferentiableAt ℝ F p := hf.comp p (chartDiff p)
    have hS : DifferentiableAt ℝ S p := hF.fst.add hF.snd
    have fstD : DifferentiableAt ℝ (fun z : Point => z.1) p := differentiableAt_fst
    have sndD : DifferentiableAt ℝ (fun z : Point => z.2) p := differentiableAt_snd
    have ca : DifferentiableAt ℝ (angularVelocity f) p := by
      simpa only [angularVelocity,div_eq_mul_inv] using (hF.snd.sub (sndD.mul hS)).mul (fstD.inv hr)
    exact (differentiableAt_fst.mul hw).smul (hS.prodMk ca)
  have der (d : Point) :
      let H := L (fderiv ℝ chartToPool p d)
      let a := fderiv ℝ w p d
      let J := fderiv ℝ G p d
      J.1 = (d.1*w p+p.1*a)*S p + (p.1*w p)*(H.1+H.2) ∧
      J.2 = a*((F p).2-p.2*S p)+w p*(H.2-d.2*S p-p.2*(H.1+H.2)) := by
    intro H a J
    let t := fun u : ℝ => p+u • d
    obtain ⟨df,dw,dt⟩ := along d
    have e : t 0=p := by simp [t]
    have j := (show HasFDerivAt G (fderiv ℝ G p) (t 0) from by rw [e]; exact dG.hasFDerivAt).comp_hasDerivAt 0 dt
    have j₁ : HasDerivAt (fun u => (G (t u)).1) J.1 0 := j.fst
    have j₂ : HasDerivAt (fun u => (G (t u)).2) J.2 0 := j.snd
    have d₁ : HasDerivAt (fun u => (F (t u)).1) H.1 0 := df.fst
    have d₂ : HasDerivAt (fun u => (F (t u)).2) H.2 0 := df.snd
    have dx : HasDerivAt (fun u => (t u).1) d.1 0 := dt.fst
    have dy : HasDerivAt (fun u => (t u).2) d.2 0 := dt.snd
    have dS : HasDerivAt (fun u => S (t u)) (H.1+H.2) 0 := d₁.add d₂
    have jd₁ := j₁.unique ((dx.mul dw).mul dS)
    have jd₂ := dw.mul (d₂.sub (dy.mul dS))
    have jgen : (fun u => (G (t u)).2) =ᶠ[𝓝 0] fun u => w (t u)*((F (t u)).2-(t u).2*S (t u)) := by
      have h : ∀ᶠ u in 𝓝 0, (t u).1≠0 := dx.continuousAt.eventually_ne (e ▸ hr)
      filter_upwards [h] with u hu
      change (t u).1*w (t u)*(((F (t u)).2-(t u).2*S (t u))/(t u).1) = _
      field_simp
    have je := j₂.unique (jd₂.congr_of_eventuallyEq jgen)
    change J.1=(d.1*w (t 0)+(t 0).1*a)*S (t 0)+_ at jd₁
    change J.2=a*((F (t 0)).2-(t 0).2*S (t 0))+w (t 0)*(H.2-(d.2*S (t 0)+(t 0).2*(H.1+H.2))) at je
    simp only [e] at jd₁ je
    exact ⟨by simpa [t] using jd₁,by rw [je]; ring⟩
  have a := (der (1,0)).1
  have b := (der (0,1)).2
  change (fderiv ℝ G p (1,0)).1 + (fderiv ℝ G p (0,1)).2 = _
  rw [a,b,dchart,dchart,scalar_split _ (polarVelocity f p)]
  simp only [one_mul,zero_mul,mul_zero,mul_one,sub_zero,zero_sub,add_zero,zero_add]
  rw [linear_split L (1-p.2,p.2),linear_split L (-p.1,p.1)]
  change _ = p.1*(w p*((L (1,0)).1+(L (0,1)).2)+
    (S p*fderiv ℝ w p (1,0)+(((F p).2-p.2*S p)/p.1)*fderiv ℝ w p (0,1)))
  simp only [Prod.fst_add,Prod.snd_add,Prod.smul_fst,Prod.smul_snd,smul_eq_mul]
  field_simp [hr]
  ring


private theorem saturation {a b : ℝ} (ha : 0<a) (hb : b<1) :
    ∃ S : ℝ → ℝ, ContDiff ℝ 1 S ∧ (∀ x, S x ∈ Ioo 0 1) ∧ ∀ x ∈ Icc a b, S =ᶠ[𝓝 x] id := by
  let l := min a (1-b)/4
  have hl : 0<l := div_pos (lt_min ha (sub_pos.mpr hb)) (by norm_num)
  let g := fun x => l+(x-l)*Real.smoothTransition ((x-l)/l)
  have pos x : 0<g x := by
    dsimp only [g]
    rcases le_total x l with h|h
    · rw [Real.smoothTransition.zero_of_nonpos (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h) hl.le)]
      simpa using hl
    · exact add_pos_of_pos_of_nonneg hl <| mul_nonneg (sub_nonneg.mpr h) (Real.smoothTransition.nonneg _)
  have eq x (h : 2*l<x) : g x=x := by
    dsimp only [g]
    rw [Real.smoothTransition.one_of_one_le ((one_le_div hl).mpr (by linarith))]
    ring
  have cg : ContDiff ℝ 1 g := by dsimp [g]; fun_prop
  refine ⟨fun x => g x/(g x+g (1-x)),cg.div (cg.add (cg.comp (contDiff_const.sub contDiff_id))) (fun x => (add_pos (pos _) (pos _)).ne'),
    fun x => ⟨div_pos (pos _) (add_pos (pos _) (pos _)), (div_lt_one (add_pos (pos _) (pos _))).mpr
    (lt_add_of_pos_right _ (pos _))⟩,?_⟩
  intro x hx
  have hlow : 2*l<x := by dsimp [l]; linarith [min_le_left a (1-b),hx.1]
  have hhigh : x<1-2*l := by dsimp [l]; linarith [min_le_right a (1-b),hx.2]
  filter_upwards [Ioo_mem_nhds hlow hhigh] with y hy
  rw [eq y hy.1,eq (1-y) (by linarith [hy.2])]
  simp

/-- A positive change in speed yields a smooth chart vector field with negative
divergence on a chosen interior rectangle. Its transverse component has the
sign of the displacement from the continuously clipped angular nullcline,
with the common orientation sign `e`. -/
theorem exists_ordered_flux (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β a b l u : ℝ} (hβ : 0<β) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (ha : 0<a) (hab : a<b) (hb : b<1) (hl : 0<l) (hu : u<1) :
    ∃ (e : ℝ) (R : ℝ → Icc a b) (F : Point → Point), e ≠ 0 ∧ Continuous R ∧ ContDiff ℝ 1 F ∧
      ∀ z : Point, z.1 ∈ Ioo a b → z.2 ∈ Ioo l u →
        (∃ q : ℝ, 0<q ∧ F z=q • polarVelocity (planarFlow P hP ρ β) z) ∧ divergence F z<0 ∧
        (0<e*(F z).2 → (R z.2:ℝ)<z.1) ∧ (e*(F z).2<0 → z.1<(R z.2:ℝ)) := by
  let f := planarFlow P hP ρ β
  obtain ⟨sR,hsR,rmem,rid⟩ := saturation ha hb
  obtain ⟨sC,hsC,cmem,cid⟩ := saturation hl hu
  let S := fun z : Point => (sR z.1,sC z.2)
  have cs : ContDiff ℝ 1 S := (hsR.comp contDiff_fst).prodMk (hsC.comp contDiff_snd)
  obtain ⟨e,he,hk⟩ : ∃ e : ℝ, e*e=1 ∧ ∀ p, 0<e*scalar P hP p := by
    have signs p := (scalar_residual P hP (poolAt p) (fitted P hP p)
      (weighted_ranking P hP (poolAt p)).exists.choose_spec.2.2.1).2.2
    rcases lt_or_gt_of_ne hnBT with neg|pos
    · exact ⟨1,by norm_num,fun p => by simpa using (show 0<scalar P hP p from (signs p).1.mpr neg)⟩
    · exact ⟨-1,by norm_num,fun p => by simpa using (show scalar P hP p<0 from (signs p).2.mpr pos)⟩
  have ok {t : ℝ} (ht : t ∈ Icc a b) : t ∈ Ioo 0 1 := ⟨ha.trans_le ht.1,ht.2.trans_lt hb⟩
  let H := angularSignal P hP ρ β
  let A := angularCoefficient P hP
  have order c (hc : c ∈ Ioo 0 1) := radial_order P hP ρ hβ hc (fun r _ => hk (polar c r))
  obtain ⟨R,cR,root⟩ := continuous_clamped_zero hab (fun c r => e*H (sC c) r) (by
    apply continuous_iff_continuousAt.mpr
    intro z
    have pair : Continuous (fun p : ℝ × Icc a b => (sC p.1,(p.2:ℝ))) :=
      (hsC.continuous.comp continuous_fst).prodMk (continuous_subtype_val.comp continuous_snd)
    exact continuousAt_const.mul ((signal_continuous hP ρ β (cmem z.1) (ok z.2.property)).comp
      (x := z) (f := fun p : ℝ × Icc a b => (sC p.1,(p.2:ℝ))) pair.continuousAt))
    (fun s => (order _ (cmem s)).2.mono (fun _ hx => ok hx))
  let B := fun c => A (sC c) (R c)
  have cB : Continuous B := continuous_iff_continuousAt.mpr fun s =>
    (coefficient_continuous hP (cmem s) (ok (R s).property)).comp (x := s)
      (f := fun c => (sC c,(R c:ℝ))) (hsC.continuous.prodMk (continuous_subtype_val.comp cR)).continuousAt
  let I := fun c => ∫ t in (0:ℝ)..c, B t/β
  have ci := cB.div_const β
  have dI (c : ℝ) : HasDerivAt I (B c/β) c := intervalIntegral.integral_hasDerivAt_right
    (ci.intervalIntegrable ..) ci.aestronglyMeasurable.stronglyMeasurableAtFilter ci.continuousAt
  have hI : ContDiff ℝ 1 I := contDiff_one_iff_deriv.mpr ⟨fun c => (dI c).differentiableAt,
    (show deriv I=(fun c => B c/β) from funext fun c => (dI c).deriv) ▸ ci⟩
  let G := logZ P hP ρ β
  let W := fun z : Point => Real.exp (G (chartToPool z)+I z.2)
  let F := fun z : Point => (z.1*W z) • polarVelocity f z
  have chart : ContDiff ℝ 1 chartToPool := by unfold chartToPool polar; fun_prop
  have ws (z : Point) (hr : z.1 ∈ Ioo 0 1) (hc : z.2 ∈ Ioo 0 1) : ContDiffAt ℝ 1 W z := by
    have a : ContDiffAt ℝ 1 G (chartToPool z) := (logZ_smooth P hP ρ β (polar_mem hc hr)).of_le (by simp)
    exact Real.contDiff_exp.contDiffAt.comp z ((a.comp z chart.contDiffAt).add ((hI.comp contDiff_snd).contDiffAt))
  have fs (z : Point) (hr : z.1 ∈ Ioo 0 1) (hc : z.2 ∈ Ioo 0 1) : ContDiffAt ℝ 1 F z := by
    have a : ContDiffAt ℝ 1 f (chartToPool z) := (flow_smooth P hP ρ β (polar_mem hc hr)).of_le (by simp)
    have h : ContDiffAt ℝ 1 (fun y => f (chartToPool y)) z := a.comp z chart.contDiffAt
    have hs := h.fst.add h.snd
    have hang : ContDiffAt ℝ 1 (angularVelocity f) z :=
      (h.snd.sub (contDiffAt_snd.mul hs)).div contDiffAt_fst hr.1.ne'
    exact (contDiffAt_fst.mul (ws z hr hc)).smul (hs.prodMk hang)
  have extSmooth : ContDiff ℝ 1 (F ∘ S) := contDiff_iff_contDiffAt.mpr fun z =>
    (fs (S z) (rmem z.1) (cmem z.2)).comp z cs.contDiffAt
  have en : e≠0 := fun eq => by simp [eq] at he
  refine ⟨e,R,F ∘ S,en,cR,extSmooth,?_⟩
  intro z hr hc
  have hr' := ok (Ioo_subset_Icc_self hr)
  have hc' : z.2 ∈ Ioo 0 1 := ⟨hl.trans hc.1,hc.2.trans hu⟩
  have loc : S =ᶠ[𝓝 z] id := by
    filter_upwards [continuous_fst.continuousAt.tendsto.eventually (rid z.1 (Ioo_subset_Icc_self hr)),
      continuous_snd.continuousAt.tendsto.eventually (cid z.2 (Ioo_subset_Icc_self hc))] with y h1 h2
    exact Prod.ext h1 h2
  have same : F ∘ S =ᶠ[𝓝 z] F := loc.mono fun _ eq => congrArg F eq
  have cs0 : sC z.2=z.2 := (cid z.2 (Ioo_subset_Icc_self hc)).eq_of_nhds
  rw [same.eq_of_nhds,show divergence (F ∘ S) z=divergence F z by simp [divergence,same.fderiv_eq]]
  have qpos : 0<z.1*W z := mul_pos hr'.1 (Real.exp_pos _)
  refine ⟨⟨z.1*W z,qpos,rfl⟩,?_⟩
  obtain ⟨v,hv,signal⟩ := angularVelocity_signal P hP ρ β z hr'.1
  let D := angularVelocity f z
  change D=v*H z.2 z.1 at signal
  have rr := root z.2 z.1 hr
  rw [cs0] at rr
  have eq₂ : e*(F z).2=(z.1*W z*v)*(e*H z.2 z.1) := by
    change e*((z.1*W z)*D)=_
    rw [signal]; ring
  refine ⟨?_,fun h => rr.1 ((mul_pos_iff_of_pos_left (mul_pos qpos hv)).mp (eq₂ ▸ h)),
    fun h => rr.2 (neg_of_mul_neg_right (eq₂ ▸ h) (mul_pos qpos hv).le)⟩
  have nonneg : 0 ≤ (A z.2 z.1-B z.2)*D := by
    by_cases hz : e*H z.2 z.1=0
    · rw [signal,(mul_eq_zero.mp hz).resolve_left en]; simp
    have ord := (order z.2 hc').1
    have m : 0 < (e*A z.2 z.1-e*A z.2 (R z.2))*(e*H z.2 z.1) := by
      rcases lt_or_gt_of_ne hz with n|p
      · exact mul_pos_of_neg_of_neg (sub_neg.mpr (ord hr' (ok (R z.2).property) (rr.2 n))) n
      · exact mul_pos (sub_pos.mpr (ord (ok (R z.2).property) hr' (rr.1 p))) p
    dsimp only [B]
    rw [cs0,signal]
    apply le_of_lt
    convert mul_pos hv m using 1
    linear_combination -v*(A z.2 z.1-A z.2 (R z.2))*H z.2 z.1*he
  let p := chartToPool z
  have hp : p ∈ triangle := polar_mem hc' hr'
  have gD := (logZ_smooth P hP ρ β hp).differentiableAt (by simp)
  have sD := (flow_smooth P hP ρ β hp).differentiableAt (by simp)
  have dg := gD.hasFDerivAt.comp z (chart.differentiable (by simp) z).hasFDerivAt
  have di := (dI z.2).hasFDerivAt.comp z (hasFDerivAt_snd (𝕜 := ℝ) (p := z))
  have dW : fderiv ℝ W z (polarVelocity f z) = W z * (fderiv ℝ G p (f p) + B z.2/β *D) := by
    rw [show fderiv ℝ W z = _ from (dg.add di).exp.fderiv]
    simp only [ContinuousLinearMap.smul_apply,ContinuousLinearMap.add_apply,ContinuousLinearMap.comp_apply,
      ContinuousLinearMap.toSpanSingleton_apply,smul_eq_mul,chart_velocity f z hr'.1.ne']
    dsimp [W,D,p,G,polarVelocity,ContinuousLinearMap.snd]
    ring
  have th : theta P hP p (f p) = -A z.2 z.1*D := by
    dsimp [theta,A,angularCoefficient,D,angularVelocity,p,chartToPool,polar]
    field_simp [hr'.1.ne']
    ring
  have div := divergence_identity P hP ρ hβ hp
  change divergence f p = -2+theta P hP p (f p)/β - fderiv ℝ G p (f p) at div
  rw [th] at div
  have eqDiv : divergence F z = z.1*W z*(-2 - (A z.2 z.1-B z.2)*D/β) := by
    rw [show divergence F z = _ from flux_divergence f W z hr'.1.ne' sD ((ws z hr' hc').differentiableAt (by simp)), dW, div]
    ring
  rw [eqDiv]
  exact mul_neg_of_pos_of_neg qpos (by linarith [div_nonneg nonneg hβ.le])

end PreferenceLearning.Planar
