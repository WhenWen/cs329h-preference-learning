import PreferenceLearning.PlanarOrientation
import PreferenceLearning.RadialThreshold
import PreferenceLearning.PlanarMultiplier

namespace PreferenceLearning.Planar

open Set Filter MeasureTheory
open scoped Topology

/-- Polar coordinates about the third vertex. -/
def polar (c r : ℝ) : Point := (r*(1-c),r*c)

private theorem polar_mem {c r : ℝ} (hc : c ∈ Ioo 0 1) (hr : r ∈ Ioo 0 1) : polar c r ∈ triangle :=
  ⟨mul_pos hr.1 (sub_pos.mpr hc.2),mul_pos hr.1 hc.1,by dsimp [polar]; linarith only [hr.2]⟩

noncomputable def angularCoefficient (P : Items → Items → ℝ) (hP : Admissible P) (c r : ℝ) :=
  let p := polar c r
  let w := toReward P hP p
  scalar P hP p*weight w 0*weight w 1/density p w*r^2

noncomputable def angularSignal (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) (β c r : ℝ) :=
  let w := toReward P hP (polar c r)
  (1-c)*ρ.mass 1*Real.exp ((w.2-w.1)/β) - c*ρ.mass 0

private theorem coefficient_continuous {P : Items → Items → ℝ} (hP : Admissible P)
    {c r : ℝ} (hc : c ∈ Ioo 0 1) (hr : r ∈ Ioo 0 1) :
    ContinuousAt (fun z : Point => angularCoefficient P hP z.1 z.2) (c,r) := by
  let p := fun z : Point => polar z.1 z.2
  have cp : Continuous p := by dsimp [p,polar]; fun_prop
  have hp := polar_mem hc hr
  let w := fun z => toReward P hP (p z)
  have cw : ContinuousAt w (c,r) := (toReward_smooth P hP hp).continuousAt.comp (x := (c,r)) (f := p) cp.continuousAt
  have ck := (scalar_smooth P hP hp).continuousAt.comp (f := p) (x := (c,r)) cp.continuousAt
  have wh (i) : ContinuousAt (fun z => weight (w z) i) (c,r) := by
    have cs := (edge_smooth i).continuous.continuousAt.comp cw
    exact (cs.mul (continuousAt_const.sub cs)).inv₀ (inv_pos.mp (weight_pos _ _)).ne'
  have dp := (reward_jacobian P hP hp).1.ne'
  exact ((((ck.mul (wh 0)).mul (wh 1)).div
    (((cp.continuousAt.fst.mul (wh 0)).add (cp.continuousAt.snd.mul (wh 1))).add
    (((continuousAt_const.sub cp.continuousAt.fst).sub cp.continuousAt.snd).mul (wh 2))) dp).mul
    (continuousAt_snd.pow 2))

private theorem signal_continuous {P : Items → Items → ℝ} (hP : Admissible P) (ρ : Pool Items)
    (β : ℝ) {c r : ℝ} (hc : c ∈ Ioo 0 1) (hr : r ∈ Ioo 0 1) :
    ContinuousAt (fun z : Point => angularSignal P hP ρ β z.1 z.2) (c,r) := by
  have cp : Continuous (fun z : Point => polar z.1 z.2) := by unfold polar; fun_prop
  have cw := (toReward_smooth P hP (polar_mem hc hr)).continuousAt.comp (x := (c,r)) (f := fun z : Point => polar z.1 z.2) cp.continuousAt
  exact (((continuousAt_const.sub continuousAt_fst).mul continuousAt_const).mul
    (((cw.snd.sub cw.fst).div_const β).rexp)).sub (continuousAt_fst.mul continuousAt_const)

private theorem radial_reward_derivative (P : Items → Items → ℝ) (hP : Admissible P)
    {c r : ℝ} (hc : c ∈ Ioo 0 1) (hr : r ∈ Ioo 0 1) :
    let p := polar c r
    let w := toReward P hP p
    let K := scalar P hP p * weight w 2 / density p w
    HasDerivAt (fun s => (toReward P hP (polar c s)).1) (-K*c*weight w 1) r ∧
    HasDerivAt (fun s => (toReward P hP (polar c s)).2) (K*(1-c)*weight w 0) r := by
  intro p w K
  have hp := polar_mem hc hr
  have d : HasDerivAt (polar c) ((1-c,c):Point) r := by
    simpa [polar] using ((hasDerivAt_id r).mul_const (1-c)).prodMk ((hasDerivAt_id r).mul_const c)
  let L := fderiv ℝ (toReward P hP) p
  have h := (((toReward_smooth P hP hp).differentiableAt (by simp)).hasFDerivAt.comp_hasDerivAt r d)
  change HasDerivAt _ (L (1-c,c)) r at h
  have e : L (1-c,c) = (1-c) • L (1,0) + c • L (0,1) := by
    conv_lhs => rw [show ((1-c,c):Point) = (1-c) • ((1,0):Point) + c • ((0,1):Point) by ext <;> simp,
      map_add,map_smul,map_smul]
  obtain ⟨_,_,_,ux,uy,vx,vy,_⟩ := reward_jacobian P hP hp
  constructor
  · convert (show HasDerivAt _ (L (1-c,c)).1 r from h.fst) using 1
    rw [e]
    change -K*c*weight w 1 = (1-c)*(fderiv ℝ (toReward P hP) _ (1,0)).1 + c*(fderiv ℝ (toReward P hP) _ (0,1)).1
    rw [ux,uy]
    dsimp [K,density,p,w,polar]; ring
  · convert (show HasDerivAt _ (L (1-c,c)).2 r from h.snd) using 1
    rw [e]
    change K*(1-c)*weight w 0 = (1-c)*(fderiv ℝ (toReward P hP) _ (1,0)).2 + c*(fderiv ℝ (toReward P hP) _ (0,1)).2
    rw [vx,vy]
    dsimp [K,density,p,w,polar]; ring

private theorem fraction_increases {a b d A B D : ℝ}
    (ha : 0<a) (hb : 0<b) (hD : 0<D) (haA : a<A) (hbB : b<B) (hDd : D<d) :
    a*b/(a+b+d) < A*B/(A+B+D) := by
  apply (div_lt_div_iff₀ (by linarith) (by linarith)).mpr
  have h1 := mul_lt_mul_of_pos_left hbB (mul_pos ha (ha.trans haA))
  have h2 := mul_lt_mul_of_pos_left haA (mul_pos hb (hb.trans hbB))
  have h3 := mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_right haA hb) hD
  have h4 := mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left hbB (ha.trans haA)) hD
  have h5 := mul_lt_mul_of_pos_left hDd (mul_pos (ha.trans haA) (hb.trans hbB))
  linarith

/-- On each ray the coefficient of the angular one-form and the signed angular
velocity are both strictly monotone in the radial mass, in the same sense. -/
theorem radial_order (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β c e : ℝ} (hβ : 0 < β) (hc : c ∈ Ioo 0 1)
    (hk : ∀ r ∈ Ioo 0 1, 0 < e * scalar P hP (polar c r)) :
    StrictMonoOn (fun r => e*angularCoefficient P hP c r) (Ioo 0 1) ∧
    StrictMonoOn (fun r => e*angularSignal P hP ρ β c r) (Ioo 0 1) := by
  let w := fun r => toReward P hP (polar c r)
  let l := fun i r => e*ell P (w r) i
  have lp i r (hr : r ∈ Ioo 0 1) : 0 < l i r := by
    change 0 < e*(residual P (w r) i*weight (w r) i)
    rw [scalar_eq P hP (polar_mem hc hr), ←mul_assoc, ←mul_assoc]
    have hmass := (poolAt (polar c r)).positive i
    rw [poolAt_mass (polar_mem hc hr)] at hmass
    exact mul_pos (mul_pos (hk r hr) hmass) (weight_pos ..)
  have slopes r (hr : r ∈ Ioo 0 1) :
      0 < deriv (l 0) r ∧ 0 < deriv (l 1) r ∧ 0 < deriv (fun s => -l 2 s) r ∧
      0 < deriv (fun s => e*angularSignal P hP ρ β c s) r := by
    let p := polar c r
    let K := scalar P hP p*weight (w r) 2/density p (w r)
    have hK : 0<e*K := by
      change 0 < e*(scalar P hP p*weight (w r) 2/density p (w r))
      rw [←mul_div_assoc,←mul_assoc]
      exact div_pos (mul_pos (hk r hr) (weight_pos ..)) (reward_jacobian P hP (polar_mem hc hr)).1
    obtain ⟨du,dv⟩ := radial_reward_derivative P hP hc hr
    change HasDerivAt (fun s => (w s).1) (-K*c*weight (w r) 1) r at du
    change HasDerivAt (fun s => (w s).2) (K*(1-c)*weight (w r) 0) r at dv
    let b := ellSlope P (w r)
    have d0 : HasDerivAt (l 0) (e*(b 0*(K*(1-c)*weight (w r) 0))) r :=
      ((oddsWeight_derivative (cyclicProb P 0) _).comp r dv).const_mul e
    have d1 : HasDerivAt (l 1) (e*(b 1*(-(-K*c*weight (w r) 1)))) r :=
      ((oddsWeight_derivative (cyclicProb P 1) _).comp r du.neg).const_mul e
    have d2 : HasDerivAt (fun s => -l 2 s)
        (-(e*(b 2*((-K*c*weight (w r) 1)-(K*(1-c)*weight (w r) 0))))) r :=
      (((oddsWeight_derivative (cyclicProb P 2) _).comp r (du.sub dv)).const_mul e).neg
    have dS := (((((dv.sub du).div_const β).exp.const_mul ((1-c)*ρ.mass 1)).sub_const (c*ρ.mass 0)).const_mul e)
    change HasDerivAt (fun s => e*angularSignal P hP ρ β c s) _ r at dS
    rw [d0.deriv,d1.deriv,d2.deriv,dS.deriv]
    have v₀ := mul_pos (mul_pos hK (sub_pos.mpr hc.2)) (weight_pos (w r) 0)
    have v₁ := mul_pos (mul_pos hK hc.1) (weight_pos (w r) 1)
    have B (i) : 0<b i := beta_pos P hP _ _
    refine ⟨by nlinarith only [mul_pos (B 0) v₀],by nlinarith only [mul_pos (B 1) v₁],
      by nlinarith only [mul_pos (B 2) (add_pos v₀ v₁)],?_⟩
    have g := mul_pos (mul_pos (mul_pos (sub_pos.mpr hc.2) (ρ.positive 1)) (Real.exp_pos (((w r).2-(w r).1)/β))) (div_pos (add_pos v₀ v₁) hβ)
    dsimp only [Pi.sub_apply]
    convert g using 1
    ring
  have inc (g : ℝ → ℝ) (d : ∀ t ∈ Ioo 0 1, 0 < deriv g t) : StrictMonoOn g (Ioo 0 1) :=
    strictMonoOn_of_deriv_pos (convex_Ioo ..)
      (fun t ht => (differentiableAt_of_deriv_ne_zero (d t ht).ne').continuousAt.continuousWithinAt)
      (fun t ht => d t (interior_subset ht))
  refine ⟨?_,inc _ fun r hr => (slopes r hr).2.2.2⟩
  have form r (hr : r ∈ Ioo 0 1) :
      (e*angularCoefficient P hP c r)*(c*(1-c)) =
        l 0 r * l 1 r / (l 0 r + l 1 r + l 2 r) := by
    let p := polar c r
    let h := weight (w r)
    let k := scalar P hP p
    have leq i : l i r=e*(k*masses p i*h i) := by dsimp [l,ell]; rw [scalar_eq P hP (polar_mem hc hr)]
    have nz : e*k ≠ 0 := (hk r hr).ne'
    have hd : density p (w r) ≠ 0 := (reward_jacobian P hP (polar_mem hc hr)).1.ne'
    have nzsum : l 0 r+l 1 r+l 2 r ≠ 0 := (add_pos (add_pos (lp 0 r hr) (lp 1 r hr)) (lp 2 r hr)).ne'
    change (e*(k*h 0*h 1/density p (w r)*r^2))*_ = _
    rw [eq_div_iff nzsum,leq,leq,leq]
    field_simp [hd]
    dsimp [p,polar,density,masses,h]; ring
  intro a ha b hb hab
  have ab := fraction_increases (lp 0 a ha) (lp 1 a ha) (lp 2 b hb)
    (inc (l 0) (fun r hr => (slopes r hr).1) ha hb hab)
    (inc (l 1) (fun r hr => (slopes r hr).2.1) ha hb hab)
    (neg_lt_neg_iff.mp (inc (fun r => -l 2 r) (fun r hr => (slopes r hr).2.2.1) ha hb hab))
  rw [← form a ha,← form b hb] at ab
  exact (mul_lt_mul_iff_left₀ (mul_pos hc.1 (sub_pos.mpr hc.2))).mp ab


private theorem periodic_max {g : ℝ → ℝ} {T : ℝ} (hT : 0<T) (hp : Function.Periodic g T)
    (hg : Continuous g) : ∃ t ∈ Icc 0 T, ∀ s, g s ≤ g t := by
  obtain ⟨t,ht,h⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hT.le) hg.continuousOn
  refine ⟨t,ht,fun s => ?_⟩
  have e := hp.image_Icc hT 0
  rw [zero_add] at e
  obtain ⟨q,hq,eq⟩ := e.symm ▸ (mem_range_self s : g s ∈ range g)
  exact eq ▸ h hq

private theorem periodic_bounds {g : ℝ → ℝ} {T : ℝ} (hT : 0<T) (hp : Function.Periodic g T)
    (hg : Continuous g) (hv : ∀ t, g t ∈ Ioo 0 1) :
    ∃ a b : ℝ, 0<a ∧ b<1 ∧ ∀ t, g t ∈ Ioo a b := by
  obtain ⟨u,_,hu⟩ := periodic_max hT hp hg
  obtain ⟨l,_,hl⟩ := periodic_max hT (hp.comp Neg.neg) hg.neg
  refine ⟨g l/2,(1+g u)/2,by linarith [(hv l).1],by linarith [(hv u).2],fun t => ?_⟩
  have h : -(g t) ≤ -(g l) := hl t
  constructor <;> linarith [hu t,(hv l).1,(hv u).2]

/-- A closed scalar angle path integrates a continuous function of the angle to
zero. Subtracting the value at the clipped zero thus compares the radial form
strictly with an exact differential. -/
private theorem circulation_sign {T e : ℝ} (hT : 0<T) (he : e*e=1)
    (r c d : ℝ → ℝ) (A H : ℝ → ℝ → ℝ)
    (hrp : Function.Periodic r T) (hcp : Function.Periodic c T)
    (hr : Continuous r) (hc : Continuous c) (hd : Continuous d)
    (hdr : ∀ t, HasDerivAt c (d t) t) (hrv : ∀ t, r t ∈ Ioo 0 1) (hcv : ∀ t, c t ∈ Ioo 0 1)
    (ha : ∀ s ∈ Ioo 0 1, ∀ x ∈ Ioo 0 1, ContinuousAt (fun p : Point => A p.1 p.2) (s,x))
    (hh : ∀ s ∈ Ioo 0 1, ∀ x ∈ Ioo 0 1, ContinuousAt (fun p : Point => H p.1 p.2) (s,x))
    (hm : ∀ s ∈ Ioo 0 1, StrictMonoOn (fun x => e*A s x) (Ioo 0 1) ∧
      StrictMonoOn (fun x => e*H s x) (Ioo 0 1))
    (signal : ∀ t, ∃ v>0, d t=v*H (c t) (r t)) (hn : ∃ t ∈ Icc 0 T, d t ≠ 0) :
    0 < ∫ t in (0:ℝ)..T, A (c t) (r t)*d t := by
  obtain ⟨a,b,alo,bhi,rbound⟩ := periodic_bounds hT hrp hr hrv
  obtain ⟨l,u,llo,uhi,cbound⟩ := periodic_bounds hT hcp hc hcv
  have hab := (rbound 0).1.trans (rbound 0).2
  have hlu := (cbound 0).1.trans (cbound 0).2
  let clip := fun s => max l (min s u)
  have cclip : Continuous clip := continuous_const.max (continuous_id.min continuous_const)
  have clipOK s : clip s ∈ Ioo 0 1 := ⟨llo.trans_le (le_max_left ..),
    (max_le hlu.le (min_le_right ..)).trans_lt uhi⟩
  have clipEq t : clip (c t) = c t := by simp [clip,(cbound t).1.le,(cbound t).2.le]
  let HC := fun s x => e*H (clip s) x
  have ok {x : ℝ} (hx : x ∈ Icc a b) : x ∈ Ioo 0 1 := ⟨alo.trans_le hx.1,hx.2.trans_lt bhi⟩
  obtain ⟨R,cR,hR⟩ := continuous_clamped_zero hab HC (by
    apply continuous_iff_continuousAt.mpr
    intro z
    have coord : Continuous (fun p : ℝ × Icc a b => (clip p.1,(p.2:ℝ))) :=
      (cclip.comp continuous_fst).prodMk (continuous_subtype_val.comp continuous_snd)
    exact continuousAt_const.mul ((hh _ (clipOK z.1) _ (ok z.2.property)).comp
      (x := z) (f := fun p : ℝ × Icc a b => (clip p.1,(p.2:ℝ))) coord.continuousAt))
    (fun s => (hm _ (clipOK s)).2.mono (fun _ hx => ok hx))
  let B := fun s => A (clip s) (R s)
  have cB : Continuous B := continuous_iff_continuousAt.mpr fun s =>
    (ha _ (clipOK s) _ (ok (R s).property)).comp (x := s)
      (f := fun z => (clip z,(R z : ℝ))) (cclip.prodMk (continuous_subtype_val.comp cR)).continuousAt
  let Δ := fun t => (A (c t) (r t)-B (c t))*d t
  have cA : Continuous (fun t => A (c t) (r t)) := continuous_iff_continuousAt.mpr fun t =>
    (ha _ (hcv t) _ (hrv t)).comp (x := t) (f := fun s => (c s,r s)) (hc.prodMk hr).continuousAt
  have cΔ : Continuous Δ := (cA.sub (cB.comp hc)).mul hd
  have pos (t : ℝ) (ht : d t ≠ 0) : 0 < Δ t := by
    obtain ⟨v,hv,eq⟩ := signal t
    let X := (R (c t) : ℝ)
    have eR := hR (c t) (r t) (rbound t)
    dsimp only [HC] at eR
    rw [clipEq] at eR
    have mono := (hm _ (hcv t)).1
    have hne : e*H (c t) (r t) ≠ 0 := by
      intro h
      apply ht
      rw [eq]
      have : e ≠ 0 := fun h0 => by simp [h0] at he
      rw [(mul_eq_zero.mp h).resolve_left this,mul_zero]
    have m : 0 < (e*A (c t) (r t)-e*A (c t) X)*(e*H (c t) (r t)) := by
      rcases lt_or_gt_of_ne hne with neg|pos
      · exact mul_pos_of_neg_of_neg (sub_neg.mpr (mono (hrv t) (ok (R (c t)).property) (eR.2 neg))) neg
      · exact mul_pos (sub_pos.mpr (mono (ok (R (c t)).property) (hrv t) (eR.1 pos))) pos
    dsimp only [Δ,B]
    rw [clipEq,eq]
    convert mul_pos hv m using 1
    dsimp only [X]
    linear_combination -v*(A (c t) (r t)-A (c t) (R (c t)))*H (c t) (r t)*he
  have P : 0 < ∫ t in (0:ℝ)..T, Δ t := by
    apply intervalIntegral.integral_pos hT cΔ.continuousOn
    · intro t _
      by_cases h : d t = 0
      · simp [Δ,h]
      · exact (pos t h).le
    · obtain ⟨t,ht,h⟩ := hn
      exact ⟨t,ht,pos t h⟩
  have cBd := (cB.comp hc).mul hd
  let F := fun s => ∫ z in (0:ℝ)..s, B z
  have dF (s : ℝ) : HasDerivAt F (B s) s := intervalIntegral.integral_hasDerivAt_right
    (cB.intervalIntegrable ..) cB.aestronglyMeasurable.stronglyMeasurableAtFilter cB.continuousAt
  have Z : (∫ t in (0:ℝ)..T, B (c t)*d t) = 0 := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => F (c t))
      (fun t _ => (dF (c t)).comp t (hdr t)) (cBd.intervalIntegrable ..),hcp.eq,sub_self]
  have split : Δ = fun t => A (c t) (r t)*d t - B (c t)*d t := by funext t; exact sub_mul ..
  rw [split] at P
  have hsplit := intervalIntegral.integral_sub (f := fun t => A (c t) (r t)*d t)
    (g := fun t => B (c t)*d t) (a := (0:ℝ)) (b := T)
    ((cA.mul hd).intervalIntegrable (μ := volume) ..) (cBd.intervalIntegrable ..)
  simpa only [hsplit,Z,sub_zero] using P


private theorem circulation_and_signed_area (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β T : ℝ} (hβ : 0 < β) (hT : 0<T) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (γ : ℝ → Point) (hγ : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) (nonconst : ∃ a b, γ a ≠ γ b) :
    ((∫ t in (0:ℝ)..T, theta P hP (γ t) (planarFlow P hP ρ β (γ t))) < 0) ∧
    0 < scalar P hP (γ 0) * ∫ t in (0:ℝ)..T,
      ((γ t).1*(planarFlow P hP ρ β (γ t)).2 - (γ t).2*(planarFlow P hP ρ β (γ t)).1) := by
  let f := planarFlow P hP ρ β
  let r := fun t => (γ t).1+(γ t).2
  let c := fun t => (γ t).2/r t
  let d := fun t => ((f (γ t)).2*r t - (γ t).2*((f (γ t)).1+(f (γ t)).2))/(r t)^2
  have rv t : r t ∈ Ioo 0 1 := ⟨add_pos (hγ t).1 (hγ t).2.1,by dsimp [r]; linarith [(hγ t).2.2]⟩
  have cv t : c t ∈ Ioo 0 1 := ⟨div_pos (hγ t).2.1 (rv t).1, (div_lt_one (rv t).1).mpr
    (by dsimp [r]; linarith [(hγ t).1])⟩
  have y t : (γ t).2 = c t*r t := ((div_eq_iff (rv t).1.ne').mp (show (γ t).2/r t=c t from rfl))
  have rep t : polar (c t) (r t)=γ t := by
    ext <;> dsimp [polar]
    · linarith only [y t,show r t = (γ t).1+(γ t).2 from rfl]
    · linarith only [y t]
  have xder t : HasDerivAt (fun s => (γ s).1) (f (γ t)).1 t := (hd t).fst
  have yder t : HasDerivAt (fun s => (γ s).2) (f (γ t)).2 t := (hd t).snd
  have dr t : HasDerivAt r ((f (γ t)).1+(f (γ t)).2) t := (xder t).add (yder t)
  have dc t : HasDerivAt c (d t) t := (yder t).div (dr t) (rv t).1.ne'
  have cγ := continuous_iff_continuousAt.mpr (fun t => (hd t).continuousAt)
  have cf : Continuous (fun t => f (γ t)) := continuous_iff_continuousAt.mpr fun t =>
    (flow_smooth P hP ρ β (hγ t)).continuousAt.comp (hd t).continuousAt
  have cr := continuous_iff_continuousAt.mpr fun t => (dr t).continuousAt
  have cc := continuous_iff_continuousAt.mpr fun t => (dc t).continuousAt
  have cD : Continuous d := ((cf.snd.mul cr).sub (cγ.snd.mul (cf.fst.add cf.snd))).div
    (cr.pow 2) (fun t => pow_ne_zero _ (rv t).1.ne')
  have rp : Function.Periodic r T := fun t => by simp [r,per t]
  have cp : Function.Periodic c T := fun t => by simp [c,per t,rp t]
  have sig (t : ℝ) : ∃ v > 0, d t = v*angularSignal P hP ρ β (c t) (r t) := by
    let w := toReward P hP (γ t)
    have hz : 0 < planarZ ρ β w := by unfold planarZ; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]
    refine ⟨Real.exp (w.1/β)/(planarZ ρ β w*r t),div_pos (Real.exp_pos _) (mul_pos hz (rv t).1),?_⟩
    unfold angularSignal
    rw [rep]
    change ((ρ.mass 1*Real.exp (w.2/β)/planarZ ρ β w-(γ t).2)*r t-
      (γ t).2*((ρ.mass 0*Real.exp (w.1/β)/planarZ ρ β w-(γ t).1)+
      (ρ.mass 1*Real.exp (w.2/β)/planarZ ρ β w-(γ t).2)))/(r t)^2 = _
    change _ = _*((1-c t)*ρ.mass 1*Real.exp ((w.2-w.1)/β)-c t*ρ.mass 0)
    rw [sub_div w.2 w.1 β,Real.exp_sub]
    have x : (γ t).1 = r t-c t*r t := by linarith only [y t,show r t = (γ t).1+(γ t).2 from rfl]
    rw [x,y]
    field_simp [hz.ne',(rv t).1.ne',Real.exp_ne_zero]
    ring
  obtain ⟨tm,htm,rmax⟩ := periodic_max hT rp cr
  have zeroR : (f (γ tm)).1+(f (γ tm)).2=0 :=
    (show IsLocalMax r tm from .of_forall rmax).hasDerivAt_eq_zero (dr tm)
  have nonzero := nonconstant_orbit_regular f γ hd (fun s => (flow_smooth P hP ρ β (hγ s)).of_le (by simp)) nonconst tm
  have velocity : d tm ≠ 0 := by
    intro h
    change ((f (γ tm)).2*r tm - (γ tm).2*((f (γ tm)).1+(f (γ tm)).2))/(r tm)^2=0 at h
    rw [zeroR,mul_zero,sub_zero] at h
    have v₂ := (mul_eq_zero.mp ((div_eq_zero_iff.mp h).resolve_right (pow_ne_zero _ (rv tm).1.ne'))).resolve_right (rv tm).1.ne'
    exact nonzero (Prod.ext (by dsimp; linarith only [v₂,zeroR]) v₂)
  obtain ⟨e,he,hk⟩ : ∃ e : ℝ, e*e=1 ∧ ∀ p, 0<e*scalar P hP p := by
    have signs p := (scalar_residual P hP (poolAt p) (fitted P hP p)
      (weighted_ranking P hP (poolAt p)).exists.choose_spec.2.2.1).2.2
    rcases lt_or_gt_of_ne hnBT with neg|pos
    · exact ⟨1,by norm_num,fun p => by simpa using (show 0<scalar P hP p from (signs p).1.mpr neg)⟩
    · exact ⟨-1,by norm_num,fun p => by simpa using (show scalar P hP p<0 from (signs p).2.mpr pos)⟩
  have I := circulation_sign hT he r c d (angularCoefficient P hP) (angularSignal P hP ρ β)
    rp cp cr cc cD dc rv cv (fun _ hs _ hr => coefficient_continuous hP hs hr)
    (fun _ hs _ hr => signal_continuous hP ρ β hs hr)
    (fun _ hs => radial_order P hP ρ hβ hs (fun _ _ => hk _)) sig ⟨tm,htm,velocity⟩
  have θ (t : ℝ) : theta P hP (γ t) (f (γ t)) = -(angularCoefficient P hP (c t) (r t)*d t) := by
    dsimp only [angularCoefficient]
    rw [rep]
    dsimp only [theta,d]
    field_simp [(rv t).1.ne']
    have eq : r t = (γ t).1+(γ t).2 := rfl
    rw [eq]
    ring
  constructor
  · change (∫ t in (0:ℝ)..T, theta P hP (γ t) (f (γ t))) < 0
    simp only [θ,intervalIntegral.integral_neg,neg_lt_zero]
    exact I
  · let k := scalar P hP (γ 0)
    have signed := circulation_sign hT he r c d (fun _ x => k*x^2) (angularSignal P hP ρ β)
      rp cp cr cc cD dc rv cv (fun _ _ _ _ => continuousAt_const.mul (continuousAt_snd.pow 2))
      (fun _ hs _ hr => signal_continuous hP ρ β hs hr) (fun u hu => ⟨?_,(radial_order P hP ρ hβ hu
        (fun _ _ => hk _)).2⟩) sig ⟨tm,htm,velocity⟩
    · rw [← intervalIntegral.integral_const_mul]
      convert signed using 1
      apply intervalIntegral.integral_congr
      intro t _
      change k*((γ t).1*(f (γ t)).2-(γ t).2*(f (γ t)).1) = k*(r t)^2*(d t)
      dsimp only [d]
      field_simp [(rv t).1.ne']
      dsimp only [r]
      ring
    · intro x hx y hy hxy
      change e*(k*x^2) < e*(k*y^2)
      rw [←mul_assoc,←mul_assoc]
      exact mul_lt_mul_of_pos_left (by nlinarith only [sq_nonneg (y-x),mul_pos hx.1 (sub_pos.mpr hxy)]) (hk _)

/-- The circulation of the actual DPO one-form is strictly negative over every
nonconstant periodic orbit. This argument works in the polar simplex chart:
the angular coefficient and the angular velocity have the same strict radial
ordering, and the angular level term is an exact differential. -/
theorem periodic_circulation_neg (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β T : ℝ} (hβ : 0 < β) (hT : 0<T) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (γ : ℝ → Point) (hγ : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) (nonconst : ∃ a b, γ a ≠ γ b) :
    (∫ t in (0:ℝ)..T, theta P hP (γ t) (planarFlow P hP ρ β (γ t))) < 0 :=
  (circulation_and_signed_area P hP ρ hβ hT hnBT γ hγ hd per nonconst).1

/-- The time-oriented signed area has the sign of the non-BT residual.
This is the counterclockwise/clockwise orientation criterion for a simple
closed planar orbit, with twice its signed area given by ∮ (x dy − y dx). -/
theorem periodic_orbit_signed_area (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β T : ℝ} (hβ : 0 < β) (hT : 0<T) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (γ : ℝ → Point) (hγ : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) (nonconst : ∃ a b, γ a ≠ γ b) :
    0 < scalar P hP (γ 0) * ∫ t in (0:ℝ)..T,
      ((γ t).1*(planarFlow P hP ρ β (γ t)).2 - (γ t).2*(planarFlow P hP ρ β (γ t)).1) :=
  (circulation_and_signed_area P hP ρ hβ hT hnBT γ hγ hd per nonconst).2

/-- Strict period-divergence bound for the actual three-item DPO field. -/
theorem periodic_divergence_lt (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β T : ℝ} (hβ : 0<β) (hT : 0<T) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (γ : ℝ → Point) (hγ : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) (nonconst : ∃ a b, γ a ≠ γ b) :
    (∫ t in (0:ℝ)..T, divergence (planarFlow P hP ρ β) (γ t)) < -2*T := by
  rw [divergence_period P hP ρ hβ γ hγ hd per.eq]
  exact add_lt_of_neg_right _ (mul_neg_of_pos_of_neg (one_div_pos.mpr hβ)
    (periodic_circulation_neg P hP ρ hβ hT hnBT γ hγ hd per nonconst))


/-- Numerical bound for the derivative of an actual smooth local return on a
transverse section of the three-item DPO flow. -/
theorem periodic_return_multiplier_bounds (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β : ℝ} (hβ : 0<β) (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0)
    (X : Point → Point) (hX : ∀ t : ℝ, ContDiffAt ℝ 2 X (t,0)) (hγ : ∀ t : ℝ, X (t,0) ∈ triangle)
    (hODE : ∀ t : ℝ, (fun z => fderiv ℝ X z (1,0)) =ᶠ[𝓝 (t,0)] fun z => planarFlow P hP ρ β (X z))
    (time R : ℝ → ℝ) (ht : DifferentiableAt ℝ time 0) (hR : DifferentiableAt ℝ R 0)
    (hR0 : R 0=0) (hT : 0<time 0)
    (per : Function.Periodic (fun t : ℝ => X (t,0)) (time 0))
    (nonconst : ∃ a b : ℝ, X (a,0) ≠ X (b,0))
    (hreturn : (fun s => X (time s,s)) =ᶠ[𝓝 0] fun s => X (0,R s))
    (htrans : signedArea (planarFlow P hP ρ β (X (0,0))) (fderiv ℝ X (0,0) (0,1)) ≠ 0) :
    0 < deriv R 0 ∧ deriv R 0 < Real.exp (-2*time 0) ∧ Real.exp (-2*time 0) < 1 := by
  let f := planarFlow P hP ρ β
  have hf t : ContDiffAt ℝ 1 f (X (t,0)) := (flow_smooth P hP ρ β (hγ t)).of_le (by simp)
  have m := section_return_derivative f X hX hf hODE time R ht hR hR0 hreturn htrans
  have tangent (t : ℝ) : HasDerivAt (fun s : ℝ => X (s,0)) (f (X (t,0))) t := by
    dsimp only [f]
    rw [← (hODE t).eq_of_nhds]
    exact ((hX t).differentiableAt (by norm_num)).hasFDerivAt.comp_hasDerivAt t
      ((hasDerivAt_id t).prodMk (hasDerivAt_const t 0))
  rw [m.deriv]
  exact ⟨Real.exp_pos _, Real.exp_lt_exp.mpr (periodic_divergence_lt P hP ρ hβ hT hnBT _ hγ tangent per nonconst),
    Real.exp_lt_one_iff.mpr (by linarith)⟩

end PreferenceLearning.Planar
