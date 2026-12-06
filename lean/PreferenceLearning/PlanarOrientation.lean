import PreferenceLearning.PlanarDivergence

namespace PreferenceLearning.Planar

open Set

/-- Holding the ratio of the second and third masses fixed gives a straight line
in the open simplex. Its parameter is the first mass. -/
def ratioLine (c x : ℝ) : Point := (x, (1 - x) * c)

private theorem ratioLine_mem {c x : ℝ} (hc : c ∈ Ioo 0 1) (hx : x ∈ Ioo 0 1) :
    ratioLine c x ∈ triangle := by
  refine ⟨hx.1, mul_pos (sub_pos.mpr hx.2) hc.1, ?_⟩
  change 0 < 1 - x - (1 - x) * c
  nlinarith [mul_pos (sub_pos.mpr hx.2) (sub_pos.mpr hc.2)]

/-- Directional derivative used in the periodic-orbit orientation proof. The
factor multiplying the scalar residual has strictly positive sign. -/
theorem ratioLine_reward_derivative (P : Items → Items → ℝ) (hP : Admissible P)
    {c x : ℝ} (hc : c ∈ Ioo 0 1) (hx : x ∈ Ioo 0 1) :
    let p := ratioLine c x
    let w := toReward P hP p
    let A := weight w 0 * ((1 - c)*weight w 2 + c*weight w 1) / density p w
    0 < A ∧ HasDerivAt (fun t => (toReward P hP (ratioLine c t)).2)
      (scalar P hP p * A) x := by
  intro p w A
  have hp := ratioLine_mem hc hx
  obtain ⟨hD, _, _, _, _, hvx, hvy, _⟩ := reward_jacobian P hP hp
  refine ⟨div_pos (mul_pos (weight_pos ..) (add_pos
    (mul_pos (sub_pos.mpr hc.2) (weight_pos ..)) (mul_pos hc.1 (weight_pos ..)))) hD, ?_⟩
  let L := fderiv ℝ (toReward P hP) p
  have hline : HasDerivAt (ratioLine c) ((1,-c) : Point) x := by
    have d := ((hasDerivAt_const x (1:ℝ)).sub (hasDerivAt_id x)).mul_const c
    simpa [ratioLine] using (hasDerivAt_id x).prodMk d
  have d := (((toReward_smooth P hP hp).differentiableAt (by simp)).hasFDerivAt.comp_hasDerivAt x hline).snd
  have dec : ((1,-c):Point) = (1,0) + (-c) • ((0,1):Point) := by ext <;> simp
  have lin : (L (1,-c)).2 = (L (1,0)).2 + (-c)*(L (0,1)).2 := by
    rw [dec,map_add,map_smul]; rfl
  change HasDerivAt _ (L (1,-c)).2 x at d
  convert d using 1
  rw [lin]
  change (scalar P hP p) * A = (fderiv ℝ (toReward P hP) (ratioLine c x) (1,0)).2 +
    -c * (fderiv ℝ (toReward P hP) (ratioLine c x) (0,1)).2
  rw [hvx,hvy]
  dsimp only [A,density,p,w,ratioLine]
  ring

private theorem scalar_signs (P : Items → Items → ℝ) (hP : Admissible P) (p : Point) :
    (0 < scalar P hP p ↔ (∑ i, logOdds (cyclicProb P i)) < 0) ∧
    (scalar P hP p < 0 ↔ 0 < ∑ i, logOdds (cyclicProb P i)) :=
  (scalar_residual P hP (poolAt p) (fitted P hP p)
    (weighted_ranking P hP (poolAt p)).exists.choose_spec.2.2.1).2.2

private theorem reward_order_on_ray (P : Items → Items → ℝ) (hP : Admissible P)
    {c a b : ℝ} (hc : c ∈ Ioo 0 1) (ha : a ∈ Ioo 0 1) (hb : b ∈ Ioo 0 1) (hab : a < b) :
    let v := fun x => (toReward P hP (ratioLine c x)).2
    (0 < scalar P hP (ratioLine c a) → v a < v b) ∧
    (scalar P hP (ratioLine c a) < 0 → v b < v a) := by
  intro v
  have d := fun x (hx : x ∈ Ioo 0 1) => ratioLine_reward_derivative P hP hc hx
  have cont : ContinuousOn v (Ioo 0 1) := fun x hx => (d x hx).2.continuousAt.continuousWithinAt
  constructor
  · intro h
    apply strictMonoOn_of_deriv_pos (convex_Ioo ..) cont _ ha hb hab
    intro x hx
    have hx' := interior_subset hx
    rw [(d x hx').2.deriv]
    exact mul_pos ((scalar_signs P hP _).1.mpr ((scalar_signs P hP _).1.mp h)) (d x hx').1
  · intro h
    apply strictAntiOn_of_deriv_neg (convex_Ioo ..) cont _ ha hb hab
    intro x hx
    have hx' := interior_subset hx
    rw [(d x hx').2.deriv]
    exact mul_neg_of_neg_of_pos ((scalar_signs P hP _).2.mpr ((scalar_signs P hP _).2.mp h)) (d x hx').1

/-- The field crosses the ray from an interior equilibrium toward the first
simplex vertex upward for positive residual and downward for negative residual.
The signed velocity tests the linear defining equation of the ray, so no
choice of logarithmic chart or of orbit parametrization is needed. -/
theorem orientation_ray_crossing (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β c a b : ℝ} (hβ : 0 < β) (hc : c ∈ Ioo 0 1) (ha : a ∈ Ioo 0 1)
    (hb : b ∈ Ioo 0 1) (hab : a < b) (he : planarFlow P hP ρ β (ratioLine c a) = 0) :
    let p := ratioLine c a
    let f := planarFlow P hP ρ β (ratioLine c b)
    (0 < scalar P hP p → 0 < f.2+c*f.1) ∧
    (scalar P hP p < 0 → f.2+c*f.1 < 0) := by
  intro p f
  let w := fun x => toReward P hP (ratioLine c x)
  let v := fun x => (w x).2
  let N := fun x => (1-c)*ρ.mass 1*Real.exp (v x/β) - c*ρ.mass 2
  have hZ x : 0 < planarZ ρ β (w x) := by
    unfold planarZ; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]
  have calcV x : let g := planarFlow P hP ρ β (ratioLine c x)
      g.2+c*g.1=N x/planarZ ρ β (w x) := by
    intro g
    dsimp [g,planarFlow,policyPair,ratioLine,N,v,w,planarZ]
    have hn := (hZ x).ne'
    dsimp [planarZ,w,ratioLine] at hn
    field_simp [hn]
    ring
  have hNa : N a = 0 := by
    have H := calcV a
    simp [he] at H
    exact (div_eq_zero_iff.mp H.symm).resolve_right (hZ a).ne'
  have mono {i j : ℝ} (h : v i < v j) : N i < N j := by
    exact sub_lt_sub_right (mul_lt_mul_of_pos_left
      (Real.exp_lt_exp.mpr ((div_lt_div_iff_of_pos_right hβ).mpr h))
      (mul_pos (sub_pos.mpr hc.2) (ρ.positive 1))) _
  have order := reward_order_on_ray P hP hc ha hb hab
  change (0 < scalar P hP p → 0 < (planarFlow P hP ρ β (ratioLine c b)).2 +
    c*(planarFlow P hP ρ β (ratioLine c b)).1) ∧ _
  have hval : f.2+c*f.1=N b/planarZ ρ β (w b) := calcV b
  change (0 < scalar P hP p → 0 < f.2+c*f.1) ∧ _
  rw [hval]
  exact ⟨fun h => div_pos (hNa ▸ mono (order.1 h)) (hZ b),
    fun h => div_neg_of_neg_of_pos (hNa ▸ mono (order.2 h)) (hZ b)⟩

end PreferenceLearning.Planar
