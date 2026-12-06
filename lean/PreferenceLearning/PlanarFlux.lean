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

end PreferenceLearning.Planar
