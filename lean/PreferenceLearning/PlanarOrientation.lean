import PreferenceLearning.PlanarDivergence
import Mathlib.Analysis.Calculus.DerivativeTest

namespace PreferenceLearning.Planar

open Set Filter
open scoped Topology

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

private theorem normal_velocity_formula (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    (β c x : ℝ) :
    let p := ratioLine c x
    let g := planarFlow P hP ρ β p
    let w := toReward P hP p
    g.2 + c*g.1 = ((1-c)*ρ.mass 1*Real.exp (w.2/β)-c*ρ.mass 2)/planarZ ρ β w := by
  intro p g w
  have hz : 0 < planarZ ρ β w := by unfold planarZ; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]
  dsimp [p,g,planarFlow,policyPair,ratioLine,w,planarZ]
  have hn := hz.ne'
  dsimp [planarZ,w,p,ratioLine] at hn
  field_simp [hn]
  ring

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
      g.2+c*g.1=N x/planarZ ρ β (w x) := normal_velocity_formula P hP ρ β c x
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


theorem nonconstant_orbit_regular (f : Point → Point) (γ : ℝ → Point)
    (hd : ∀ t, HasDerivAt γ (f (γ t)) t) (hs : ∀ t, ContDiffAt ℝ 1 f (γ t))
    (hn : ∃ a b, γ a ≠ γ b) (u : ℝ) : f (γ u) ≠ 0 := by
  intro hz
  let S := {t | γ t = γ u}
  have hclosed : IsClosed S := isClosed_eq (continuous_iff_continuousAt.mpr fun t => (hd t).continuousAt)
    continuous_const
  obtain ⟨K,U,hu,hLip⟩ := (hs u).exists_lipschitzOnWith
  have hOpen : IsOpen S := isOpen_iff_mem_nhds.mpr (by
    intro t ht
    have eq : γ t=γ u := ht
    have near : ∀ᶠ v in 𝓝 t, γ v ∈ U := (hd t).continuousAt.tendsto (eq ▸ hu)
    exact ODE_solution_unique_of_eventually (v := fun _ => f) (s := fun _ => U)
      (.of_forall fun _ => hLip) (near.mono fun v hv => ⟨hd v,hv⟩)
      (.of_forall fun v => ⟨by simpa only [hz] using (hasDerivAt_const v (γ u)), mem_of_mem_nhds hu⟩) eq)
  have full := (show IsClopen S from ⟨hclosed,hOpen⟩).eq_univ ⟨u,rfl⟩
  have eq (t : ℝ) : γ t=γ u := show t ∈ S from full ▸ mem_univ t
  obtain ⟨a,b,hab⟩ := hn
  exact hab ((eq a).trans (eq b).symm)

private theorem second_nonpos_at_max {h : ℝ → ℝ} {t : ℝ} (hm : IsLocalMax h t)
    (hd : ContinuousAt h t) : deriv (deriv h) t ≤ 0 := by
  by_contra! hp
  have hlo := isLocalMin_of_deriv_deriv_pos hp hm.deriv_eq_zero hd
  have eq : h =ᶠ[𝓝 t] fun _ => h t := by
    filter_upwards [hm,hlo] with u hu hv using le_antisymm hu hv
  have h2 := eq.deriv.deriv_eq
  simp at h2
  linarith

/-- At a tangency to a line of fixed second-to-third mass ratio, the derivative
of the signed normal velocity along the line is a positive multiple of `k`. -/
private theorem tangent_velocity_derivative (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β c x : ℝ} (hβ : 0 < β) (hc : c ∈ Ioo 0 1) (hx : x ∈ Ioo 0 1)
    (hz : let g := planarFlow P hP ρ β (ratioLine c x); g.2+c*g.1=0) :
    let p := ratioLine c x
    let G := fun z => (planarFlow P hP ρ β z).2+c*(planarFlow P hP ρ β z).1
    ∃ A > 0, fderiv ℝ G p (1,-c) = A * scalar P hP p := by
  intro p G
  let w := fun y => toReward P hP (ratioLine c y)
  let v := fun y => (w y).2
  let Z := fun y => planarZ ρ β (w y)
  let N := fun y => (1-c)*ρ.mass 1*Real.exp (v y/β)-c*ρ.mass 2
  have zpos : 0 < Z x := by dsimp [Z,planarZ]; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]
  have identity (y : ℝ) : G (ratioLine c y) = N y/Z y := normal_velocity_formula P hP ρ β c y
  have Nx : N x=0 := (div_eq_zero_iff.mp ((identity x).symm.trans hz)).resolve_right zpos.ne'
  let H := weight (w x) 0 * ((1-c)*weight (w x) 2+c*weight (w x) 1)/density p (w x)
  obtain ⟨hH,dv⟩ := ratioLine_reward_derivative P hP hc hx
  change HasDerivAt v (scalar P hP p * H) x at dv
  let B := (1-c)*ρ.mass 1*Real.exp (v x/β)/β*H/Z x
  refine ⟨B, ?_, ?_⟩
  · dsimp only [B]
    exact div_pos (mul_pos (div_pos (mul_pos (mul_pos (sub_pos.mpr hc.2) (ρ.positive 1))
      (Real.exp_pos _)) hβ) hH) zpos
  have line : HasDerivAt (ratioLine c) ((1,-c):Point) x := by
    simpa [ratioLine] using (hasDerivAt_id x).prodMk (((hasDerivAt_const x (1:ℝ)).sub (hasDerivAt_id x)).mul_const c)
  have dZ : DifferentiableAt ℝ Z x := by
    have dz : ContDiff ℝ 1 (planarZ ρ β) := by unfold planarZ; fun_prop
    exact (dz.differentiable (by simp) _).comp x
      (((toReward_smooth P hP (ratioLine_mem hc hx)).differentiableAt (by simp)).comp x line.differentiableAt)
  have dg := (flow_smooth P hP ρ β (ratioLine_mem hc hx)).differentiableAt (by simp)
  have dG : DifferentiableAt ℝ G p := dg.snd.add (dg.fst.const_mul c)
  have e := (dG.hasFDerivAt.comp_hasDerivAt x line).unique
    ((((dv.div_const β).exp.const_mul ((1-c)*ρ.mass 1)).sub_const (c*ρ.mass 2) |>.div dZ.hasDerivAt zpos.ne').congr_of_eventuallyEq (.of_forall identity))
  change fderiv ℝ G p (1,-c) = (_*Z x - N x*_) / (Z x)^2 at e
  rw [e,Nx]
  dsimp only [B]
  field_simp [zpos.ne',hβ.ne']
  ring


/-- A nonconstant periodic trajectory has a supporting tangent at a point of
maximal second-to-third mass ratio. The entire orbit lies below its supporting
line and every point strictly below the line is to the left of the velocity for
positive `k`, and to the right for negative `k`. -/
theorem periodic_supporting_tangent (P : Items → Items → ℝ) (hP : Admissible P)
    (ρ : Pool Items) {β T : ℝ} (hβ : 0 < β) (hT : 0 < T)
    (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0) (γ : ℝ → Point)
    (hγ : ∀ t, γ t ∈ triangle) (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (hper : Function.Periodic γ T) (hn : ∃ a b, γ a ≠ γ b) :
    ∃ (t c : ℝ), c ∈ Ioo 0 1 ∧
      (γ t).2 + c*(γ t).1 = c ∧ (∀ s, (γ s).2 + c*(γ s).1 ≤ c) ∧
      let v := planarFlow P hP ρ β (γ t)
      let k := scalar P hP (γ t)
      v.2+c*v.1=0 ∧ k*v.1 < 0 ∧
      ∀ z : Point, z.2+c*z.1<c → 0 < k*(v.1*(z.2-(γ t).2)-v.2*(z.1-(γ t).1)) := by
  let f := planarFlow P hP ρ β
  let ratio := fun s => (γ s).2 / (1-(γ s).1)
  have hden s : 0 < 1-(γ s).1 := by linarith [(hγ s).2.1,(hγ s).2.2]
  have cγ : Continuous γ := continuous_iff_continuousAt.mpr fun t => (hd t).continuousAt
  have cr : Continuous ratio := cγ.snd.div (continuous_const.sub cγ.fst) (fun s => (hden s).ne')
  obtain ⟨t, _, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hT.le) cr.continuousOn
  let c := ratio t
  have hr : Function.Periodic ratio T := fun s => by simp [ratio,hper s]
  have H (s : ℝ) : ratio s ≤ c := by
    have e := hr.image_Icc hT 0
    rw [zero_add] at e
    obtain ⟨q,hq,eq⟩ := e.symm ▸ (mem_range_self s : ratio s ∈ range ratio)
    exact eq ▸ hmax hq
  have hc : c ∈ Ioo 0 1 := ⟨div_pos (hγ t).2.1 (hden t), (div_lt_one (hden t)).mpr
    (by linarith [(hγ t).2.2])⟩
  have onLine : (γ t).2+c*(γ t).1 = c := by
    have h := (div_eq_iff (hden t).ne').mp (show (γ t).2/(1-(γ t).1)=c from rfl)
    linarith
  have support s : (γ s).2+c*(γ s).1 ≤ c := by
    have h := (div_le_iff₀ (hden s)).mp (H s)
    linarith
  let g := fun s => (γ s).2+c*(γ s).1
  let G := fun z : Point => (f z).2+c*(f z).1
  have localMax : IsLocalMax g t := .of_forall (fun s => (support s).trans_eq onLine.symm)
  have dh s : HasDerivAt g (G (γ s)) s := by
    have v₁ : HasDerivAt (fun u => (γ u).1) (f (γ s)).1 s := (hd s).fst
    have v₂ : HasDerivAt (fun u => (γ u).2) (f (γ s)).2 s := (hd s).snd
    exact v₂.add (v₁.const_mul c)
  have zeroV : G (γ t)=0 := localMax.hasDerivAt_eq_zero (dh t)
  have tangent : f (γ t) = (f (γ t)).1 • ((1,-c):Point) := by
    change (f (γ t)).2+c*(f (γ t)).1=0 at zeroV
    ext <;> simp
    linarith
  have dx : (f (γ t)).1 ≠ 0 := by
    intro he
    have nonzero := nonconstant_orbit_regular f γ hd (fun s => (flow_smooth P hP ρ β (hγ s)).of_le (by simp)) hn t
    exact nonzero (by simpa [he] using tangent)
  have hk : scalar P hP (γ t) ≠ 0 := by
    rcases lt_or_gt_of_ne hnBT with h|h
    · exact ((scalar_signs P hP _).1.mpr h).ne'
    · exact ((scalar_signs P hP _).2.mpr h).ne
  have rep : ratioLine c (γ t).1 = γ t := by
    refine Prod.ext ?_ ?_
    · rfl
    change (1-(γ t).1)*c=(γ t).2
    linarith
  have hx : (γ t).1 ∈ Ioo 0 1 := ⟨(hγ t).1,by linarith [hden t]⟩
  obtain ⟨A,hA,eqA⟩ := tangent_velocity_derivative P hP ρ hβ hc hx (by rw [rep]; exact zeroV)
  rw [rep] at eqA
  have df := (flow_smooth P hP ρ β (hγ t)).differentiableAt (by simp)
  have dG : DifferentiableAt ℝ G (γ t) := df.snd.add (df.fst.const_mul c)
  have acc := dG.hasFDerivAt.comp_hasDerivAt t (hd t)
  have hdd : deriv (deriv g) t = fderiv ℝ G (γ t) (f (γ t)) := by
    rw [show deriv g = fun s => G (γ s) from funext fun s => (dh s).deriv]
    exact acc.deriv
  have bound := second_nonpos_at_max localMax (dh t).continuousAt
  rw [hdd] at bound
  conv at bound => arg 1; arg 2; rw [tangent]
  rw [map_smul,smul_eq_mul,eqA] at bound
  have knonpos : scalar P hP (γ t)*(f (γ t)).1 ≤ 0 :=
    nonpos_of_mul_nonpos_right (a := A) (by nlinarith only [bound]) hA
  have kneg := lt_of_le_of_ne knonpos (mul_ne_zero hk dx)
  refine ⟨t,c,hc,onLine,support,zeroV,kneg,?_⟩
  intro z hz
  have prod := mul_pos_of_neg_of_neg kneg (sub_neg.mpr hz)
  change (f (γ t)).2+c*(f (γ t)).1=0 at zeroV
  have vy : (f (γ t)).2 = -c*(f (γ t)).1 := by linarith
  change 0 < scalar P hP (γ t)*((f (γ t)).1*(z.2-(γ t).2)-(f (γ t)).2*(z.1-(γ t).1))
  rw [vy]
  calc
    0 < scalar P hP (γ t) * (f (γ t)).1 * ((z.2+c*z.1) - c) := prod
    _ = _ := by linear_combination scalar P hP (γ t)*(f (γ t)).1*onLine


/-- The maximum of a nonconstant affine height on a bounded open region is
attained only at its boundary. This places every interior point strictly below
a supporting line for the boundary. -/
private theorem interior_below_support {V : Set Point} (ho : IsOpen V) (hb : Bornology.IsBounded V)
    (c M : ℝ) (hboundary : ∀ z ∈ frontier V, z.2+c*z.1 ≤ M) :
    ∀ z ∈ V, z.2+c*z.1 < M := by
  let H := fun z : Point => z.2+c*z.1
  have hH : Continuous H := continuous_snd.add (continuous_const.mul continuous_fst)
  intro z hz
  obtain ⟨b,hb',hmax⟩ := hb.isCompact_closure.exists_isMaxOn ⟨z,subset_closure hz⟩ hH.continuousOn
  have noMax (q : Point) (hq : q ∈ V) (hm : IsMaxOn H (closure V) q) : False := by
    have near : ∀ᶠ u : ℝ in 𝓝 0, (q.1,q.2+u) ∈ V := by
      have h : Continuous (fun u : ℝ => (q.1,q.2+u)) :=
        continuous_const.prodMk (continuous_const.add continuous_id)
      exact h.continuousAt.tendsto (by simpa using ho.mem_nhds hq)
    have loc : IsLocalMax (fun u : ℝ => q.2+u+c*q.1) 0 := by
      filter_upwards [near] with u hu
      simpa [H] using hm (subset_closure hu)
    have d := ((hasDerivAt_id (0:ℝ)).const_add q.2).add_const (c*q.1)
    exact one_ne_zero (loc.hasDerivAt_eq_zero d)
  have hf : b ∈ frontier V := ⟨hb',fun h => noMax b (interior_subset h) hmax⟩
  apply lt_of_lt_of_le _ (hboundary b hf)
  apply lt_of_le_of_ne (hmax (subset_closure hz))
  intro eq
  exact noMax z hz (fun u hu => (hmax hu).trans_eq eq.symm)

/-- Interior-on-the-left (positive `k`) or interior-on-the-right (negative
`k`) orientation of a hypothetical periodic DPO orbit. At a regular supporting
point the signed area with *every* point in the bounded open interior has the
specified strict sign. This is the boundary orientation in Green's theorem.
The assertion applies to any bounded open region whose boundary lies on the
orbit and does not require choosing a Jordan parametrization or an equilibrium. -/
theorem periodic_orbit_orientation (P : Items → Items → ℝ) (hP : Admissible P)
    (ρ : Pool Items) {β T : ℝ} (hβ : 0 < β) (hT : 0 < T)
    (hnBT : (∑ i, logOdds (cyclicProb P i)) ≠ 0) (γ : ℝ → Point)
    (hγ : ∀ t, γ t ∈ triangle) (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (hper : Function.Periodic γ T) (hn : ∃ a b, γ a ≠ γ b) :
    ∃ t : ℝ, ∀ V : Set Point, IsOpen V → Bornology.IsBounded V → frontier V ⊆ range γ →
      ∀ z ∈ V, let v := planarFlow P hP ρ β (γ t)
               0 < scalar P hP (γ t)*(v.1*(z.2-(γ t).2)-v.2*(z.1-(γ t).1)) := by
  obtain ⟨t,c,_,_,support,_,_,side⟩ := periodic_supporting_tangent P hP ρ hβ hT hnBT γ hγ hd hper hn
  refine ⟨t,fun V ho hb hV z hz => side z (interior_below_support ho hb c c ?_ z hz)⟩
  intro b h
  obtain ⟨s,rfl⟩ := hV h
  exact support s

end PreferenceLearning.Planar
