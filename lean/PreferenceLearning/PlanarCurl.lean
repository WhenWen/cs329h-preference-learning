import PreferenceLearning.PlanarCoordinates

namespace PreferenceLearning.Planar
open Finset Set

noncomputable def ell (P : Items → Items → ℝ) (w : Point) (i : Items) :=
  residual P w i * weight w i

noncomputable def ellSum (P : Items → Items → ℝ) (w : Point) := ∑ i, ell P w i

noncomputable def ellSlope (P : Items → Items → ℝ) (w : Point) (i : Items) :=
  ((residual P w i)^2+cyclicProb P i*(1-cyclicProb P i))*weight w i

private theorem oddsWeight_derivative (a t : ℝ) :
    let s := Real.sigmoid t
    HasDerivAt (fun u => (Real.sigmoid u-a)*(Real.sigmoid u*(1-Real.sigmoid u))⁻¹)
      (((s-a)^2+a*(1-a))*(s*(1-s))⁻¹) t := by
  intro s
  have hd := Real.hasDerivAt_sigmoid t
  have hv := hd.mul ((hasDerivAt_const t (1:ℝ)).sub hd)
  have h := (hd.sub_const a).mul (hv.inv (mul_pos (Real.sigmoid_pos _) (sub_pos.mpr (Real.sigmoid_lt_one _))).ne')
  convert h using 1
  dsimp [s]
  field_simp [(Real.sigmoid_pos t).ne',(sub_pos.mpr (Real.sigmoid_lt_one t)).ne']
  ring

private theorem beta_pos (P : Items → Items → ℝ) (hP : Admissible P) (w : Point) (i : Items) :
    0 < ellSlope P w i := by
  have ha : 0 < cyclicProb P i ∧ cyclicProb P i < 1 := by fin_cases i <;> exact ⟨hP.pos ..,hP.lt_one ..⟩
  exact mul_pos (add_pos_of_nonneg_of_pos (sq_nonneg _) (mul_pos ha.1 (sub_pos.mpr ha.2))) (weight_pos ..)

/-- Curl of the one-form in reward coordinates, evaluated with actual partial
derivatives. Its sign is strict throughout the reward domain. -/
theorem reward_curl (P : Items → Items → ℝ) (hP : Admissible P) {w : Point} (hw : w ∈ rewardDomain P) :
    let l := ell P w
    let b := ellSlope P w
    let S := ellSum P w
    let curl := deriv (fun u => ell P (u,w.2) 1 / ellSum P (u,w.2)) w.1 -
                deriv (fun v => ell P (w.1,v) 0 / ellSum P (w.1,v)) w.2
    curl = -(b 0*(l 1+l 2)+b 1*(l 0+l 2)+b 2*(l 0+l 1))/S^2 ∧
    ((0 < residualSum P w → curl < 0) ∧ (residualSum P w < 0 → 0 < curl)) := by
  intro l b S curl
  have su : S = l 0+l 1+l 2 := Fin.sum_univ_three _
  have plus (h : ∀ i, 0 < residual P w i) i : 0 < l i := mul_pos (h i) (weight_pos ..)
  have minus (h : ∀ i, residual P w i < 0) i : l i < 0 := mul_neg_of_neg_of_pos (h i) (weight_pos ..)
  have nz : S ≠ 0 := by
    rw [su]
    rcases hw with h|h
    · linarith [plus h 0,plus h 1,plus h 2]
    · linarith [minus h 0,minus h 1,minus h 2]
  have xu : HasDerivAt (fun u => ell P (u,w.2) 1) (-b 1) w.1 := by
    simpa [b,ell,ellSlope,residual,weight,edgeScores] using (oddsWeight_derivative (cyclicProb P 1) (-w.1)).comp w.1 (hasDerivAt_neg w.1)
  have yv : HasDerivAt (fun v => ell P (w.1,v) 0) (b 0) w.2 := oddsWeight_derivative _ _
  have zu : HasDerivAt (fun u => ell P (u,w.2) 2) (b 2) w.1 := by
    simpa [b,ell,ellSlope,residual,weight,edgeScores] using
      (oddsWeight_derivative (cyclicProb P 2) (w.1-w.2)).comp w.1 ((hasDerivAt_id w.1).sub_const w.2)
  have zv : HasDerivAt (fun v => ell P (w.1,v) 2) (-b 2) w.2 := by
    simpa [b,ell,ellSlope,residual,weight,edgeScores] using
      (oddsWeight_derivative (cyclicProb P 2) (w.1-w.2)).comp w.2 ((hasDerivAt_const w.2 w.1).sub (hasDerivAt_id w.2))
  have du : HasDerivAt (fun u => ellSum P (u,w.2)) (-b 1+b 2) w.1 := by
    simpa [ellSum,Fin.sum_univ_three] using (((hasDerivAt_const w.1 (l 0)).add xu).add zu)
  have dv : HasDerivAt (fun v => ellSum P (w.1,v)) (b 0-b 2) w.2 := by
    simpa [ellSum,Fin.sum_univ_three,sub_eq_add_neg] using ((yv.add (hasDerivAt_const w.2 (l 1))).add zv)
  have eqn : curl = -(b 0*(l 1+l 2)+b 1*(l 0+l 2)+b 2*(l 0+l 1))/S^2 := by
    dsimp only [curl]
    change deriv ((fun u => ell P (u,w.2) 1)/(fun u => ellSum P (u,w.2))) w.1 -
      deriv ((fun v => ell P (w.1,v) 0)/(fun v => ellSum P (w.1,v))) w.2 = _
    rw [(xu.div du nz).deriv,(yv.div dv nz).deriv]
    change (-b 1*S-l 1*(-b 1+b 2))/S^2-(b 0*S-l 0*(b 0-b 2))/S^2 = _
    rw [su]; ring
  have bp (i) : 0 < b i := beta_pos P hP w i
  refine ⟨eqn,?_⟩
  rw [eqn]
  rcases hw with h|h
  · have sp : 0 < residualSum P w := sum_pos (fun i _ => h i) univ_nonempty
    have n (i j k) := mul_pos (bp i) (add_pos (plus h j) (plus h k))
    exact ⟨fun _ => div_neg_of_neg_of_pos (by linarith [n 0 1 2,n 1 0 2,n 2 0 1]) (sq_pos_of_ne_zero nz),fun hn => False.elim (sp.not_gt hn)⟩
  · have sn : residualSum P w < 0 := sum_neg (fun i _ => h i) univ_nonempty
    have n (i j k) := mul_neg_of_pos_of_neg (bp i) (add_neg (minus h j) (minus h k))
    exact ⟨fun hp => False.elim (sn.not_gt hp),fun _ => div_pos (by linarith [n 0 1 2,n 1 0 2,n 2 0 1]) (sq_pos_of_ne_zero nz)⟩

/-- Pulling the reward-coordinate one-form back along the fitted reward map gives
the pool-coordinate one-form on every tangent direction. -/
theorem curl_form_pullback (P : Items → Items → ℝ) (hP : Admissible P) {p : Point} (hp : p ∈ triangle)
    (hk : scalar P hP p ≠ 0) (d : Point) :
    let w := toReward P hP p
    let dw := fderiv ℝ (toReward P hP) p d
    let h := weight w
    let D := p.1*h 0+p.2*h 1+(1-p.1-p.2)*h 2
    (ell P w 0*dw.1 + ell P w 1*dw.2) / ellSum P w =
      scalar P hP p*h 0*h 1/D*(p.2*d.1-p.1*d.2) := by
  intro w dw h D
  let k := scalar P hP p
  have e i : ell P w i = k*masses p i*h i := by rw [ell,scalar_eq P hP hp]
  have es : ellSum P w = k*D := by simp only [ellSum,Fin.sum_univ_three,e]; dsimp [masses,D]; ring
  have hd : 0 < D := (reward_jacobian P hP hp).1
  obtain ⟨a,b,_⟩ := coordinate_differentials P hP hp d
  change dw.1 = _ at b
  change dw.2 = _ at a
  rw [e,e,es,a,b]
  change _ = k*h 0*h 1/D*_
  dsimp only [masses,h,k,w] at *
  simp only [Matrix.cons_val_zero,Matrix.cons_val_one]
  field_simp [hd.ne',hk]
  ring

end PreferenceLearning.Planar
