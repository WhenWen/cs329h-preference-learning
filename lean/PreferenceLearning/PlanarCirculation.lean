import PreferenceLearning.PlanarOrientation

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

end PreferenceLearning.Planar
