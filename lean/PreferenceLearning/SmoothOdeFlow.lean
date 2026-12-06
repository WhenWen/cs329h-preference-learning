import PreferenceLearning.RewardFlow

namespace PreferenceLearning
open Set Filter Metric Asymptotics
open scoped Topology ContDiff NNReal

section
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

private theorem compact_flow_exists (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) (x : E) :
    ∃ z : ℝ → E, z 0=x ∧ ∀ t, HasDerivAt z (f (z t)) t := by
  obtain ⟨M,hM⟩ := hc.exists_bound_of_continuous hf.continuous
  let k : ℝ≥0 := ‖M‖₊+1
  refine linear_growth_flow f (hf.of_le (by simp)) (C := k) (by dsimp [k]; positivity) (fun x => ?_) x
  change _ ≤ (|M|+1)*(1+‖x‖)
  nlinarith only [hM x,le_abs_self M,norm_nonneg x,mul_nonneg (abs_nonneg M) (norm_nonneg x)]

noncomputable def compactFlow (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) (x : E) : ℝ → E :=
  (compact_flow_exists f hf hc x).choose

theorem compactFlow_spec (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) (x : E) :
    compactFlow f hf hc x 0=x ∧ ∀ t, HasDerivAt (compactFlow f hf hc x) (f (compactFlow f hf hc x t)) t :=
  (compact_flow_exists f hf hc x).choose_spec

omit [FiniteDimensional ℝ E] in
private theorem ode_dist {f : E → E} {K : ℝ≥0} (hk : LipschitzWith K f)
    (x y : ℝ → E) (dx : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt x (f (x t)) t)
    (dy : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt y (f (y t)) t) {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) :
    ‖x t-y t‖ ≤ ‖x 0-y 0‖*Real.exp K := by
  have H := dist_le_of_trajectories_ODE (a := 0) (b := 1) (v := fun _ => f)
    (fun _ => hk) (fun s hs => (dx s hs).continuousAt.continuousWithinAt)
    (fun s hs => (dx s (Ico_subset_Icc_self hs)).hasDerivWithinAt)
    (fun s hs => (dy s hs).continuousAt.continuousWithinAt)
    (fun s hs => (dy s (Ico_subset_Icc_self hs)).hasDerivWithinAt) le_rfl t ht
  simp only [dist_eq_norm,sub_zero] at H
  apply H.trans
  gcongr; exact mul_le_of_le_one_right K.coe_nonneg ht.2

private theorem compactFlow_endpoint_continuous (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) :
    Continuous (fun x => compactFlow f hf hc x 1) := by
  obtain ⟨K,hK⟩ := ContDiff.lipschitzWith_of_hasCompactSupport hc hf (by simp)
  apply LipschitzWith.continuous (K := ⟨Real.exp K,(Real.exp_pos _).le⟩)
  apply LipschitzWith.of_dist_le_mul
  intro x y
  have hh := ode_dist hK _ _ (fun t _ => (compactFlow_spec f hf hc x).2 t)
    (fun t _ => (compactFlow_spec f hf hc y).2 t) (right_mem_Icc.mpr zero_le_one)
  simpa [dist_eq_norm,(compactFlow_spec f hf hc x).1,(compactFlow_spec f hf hc y).1,mul_comm] using hh

omit [FiniteDimensional ℝ E] in
private theorem taylor_error {f : E → E} (hd : Differentiable ℝ f)
    {L : ℝ≥0} (hL : LipschitzWith L (fderiv ℝ f)) (x y : E) :
    ‖f y-f x-fderiv ℝ f x (y-x)‖ ≤ L*‖y-x‖^2 := by
  have h := Convex.norm_image_sub_le_of_norm_fderiv_le' (φ := fderiv ℝ f x) (x := x) (y := y)
    (C := L*‖y-x‖) (s := closedBall x ‖y-x‖) (fun v _ => hd v) (fun z hz => ?_)
    (convex_closedBall _ _) (mem_closedBall_self (norm_nonneg _)) (by simp [mem_closedBall,dist_eq_norm])
  · simpa [pow_two,mul_assoc] using h
  · have hh := hL.dist_le_mul z x
    simpa only [dist_eq_norm] using hh.trans (mul_le_mul_of_nonneg_left (mem_closedBall.mp hz) L.coe_nonneg)

/-- The derivative of the time-one map equals the endpoint of the variational
equation. Both solutions start at the prescribed initial data. -/
private theorem compactFlow_endpoint_derivative (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f)
    {K : ℝ≥0} (hk : LipschitzWith K f) (x : E) (V : ℝ → E →L[ℝ] E) (v0 : V 0=ContinuousLinearMap.id ℝ E)
    (dV : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt V (fderiv ℝ f (compactFlow f hf hc x t) ∘L V t) t) :
    HasFDerivAt (fun y => compactFlow f hf hc y 1) (V 1) x := by
  let X := compactFlow f hf hc
  obtain ⟨L,hL⟩ := ContDiff.lipschitzWith_of_hasCompactSupport (hc.fderiv ℝ) (hf.fderiv_right (m := ∞) (by simp)) (by simp)
  let k := (K:ℝ)+1
  have kp : 0 < k := by dsimp [k]; positivity
  let D := (L:ℝ)*(Real.exp K)^2
  have gap (y : E) : ‖X y 1-X x 1-V 1 (y-x)‖ ≤ (D/k*(Real.exp k-1))*‖y-x‖^2 := by
    let d := y-x
    let z := fun t => X y t-X x t-V t d
    let z' := fun t => f (X y t)-f (X x t)-fderiv ℝ f (X x t) (V t d)
    have dz t (ht : t ∈ Icc (0:ℝ) 1) : HasDerivAt z (z' t) t := by
      exact (((compactFlow_spec f hf hc y).2 t).sub ((compactFlow_spec f hf hc x).2 t)).sub
        ((ContinuousLinearMap.apply ℝ E d).hasFDerivAt.comp_hasDerivAt t (dV t ht))
    have initial : z 0=0 := by simp [z,X,d,(compactFlow_spec f hf hc x).1,(compactFlow_spec f hf hc y).1,v0]
    have derivBd t (ht : t ∈ Ico (0:ℝ) 1) : ‖z' t‖ ≤ k*‖z t‖+D*‖d‖^2 := by
      let A := fderiv ℝ f (X x t)
      have lin : ‖A (z t)‖ ≤ K*‖z t‖ := (A.le_opNorm _).trans
        (mul_le_mul_of_nonneg_right (norm_fderiv_le_of_lipschitz ℝ hk) (norm_nonneg _))
      have xx := ode_dist hk _ _ (fun t _ => (compactFlow_spec f hf hc y).2 t)
        (fun t _ => (compactFlow_spec f hf hc x).2 t) (Ico_subset_Icc_self ht)
      rw [(compactFlow_spec f hf hc y).1,(compactFlow_spec f hf hc x).1] at xx
      have err := taylor_error (hf.differentiable (by simp)) hL (X x t) (X y t)
      have eq : z' t=(f (X y t)-f (X x t)-A (X y t-X x t))+A (z t) := by
        dsimp only [z,z']; change _ = _ + A ((X y t-X x t)-V t d)
        rw [map_sub A (X y t-X x t) (V t d)]; abel
      rw [eq]
      apply (norm_add_le ..).trans
      change ‖X y t-X x t‖ ≤ ‖d‖*Real.exp K at xx
      dsimp only [D,k]
      nlinarith only [lin,err,mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) xx 2) L.coe_nonneg,norm_nonneg (z t)]
    have hh := norm_le_gronwallBound_of_norm_deriv_right_le (a := 0) (b := 1)
      (fun t ht => (dz t ht).continuousAt.continuousWithinAt)
      (fun t ht => (dz t (Ico_subset_Icc_self ht)).hasDerivWithinAt)
      (δ := 0) (by simp [initial]) derivBd 1 (right_mem_Icc.mpr zero_le_one)
    rw [gronwallBound_of_K_ne_0 kp.ne'] at hh
    convert hh using 1; simp; ring
  apply HasFDerivAt.of_isLittleO
  apply IsBigO.trans_isLittleO _ (isLittleO_pow_sub_sub x (by norm_num : 1 < 2))
  apply IsBigO.of_bound (D/k*(Real.exp k-1))
  exact Eventually.of_forall fun y => by simpa only [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg ‖y-x‖)] using gap y


/-- A compactly supported tangent lift computes the full initial-condition
derivative. The cutoff is identically one along every time-one first variation. -/
private theorem compactFlow_endpoint_jet (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) :
    ∃ (G : E × (E →L[ℝ] E) → E × (E →L[ℝ] E)) (hG : ContDiff ℝ ∞ G) (cG : HasCompactSupport G),
      ∀ x : E, HasFDerivAt (fun y => compactFlow f hf hc y 1)
        (compactFlow G hG cG (x,ContinuousLinearMap.id ℝ E) 1).2 x := by
  obtain ⟨K,hk⟩ := ContDiff.lipschitzWith_of_hasCompactSupport hc hf (by simp)
  let β : ContDiffBump (0 : E →L[ℝ] E) := ⟨Real.exp K,Real.exp K+1,Real.exp_pos _,by linarith⟩
  let G := fun z : E × (E →L[ℝ] E) => β z.2 • (f z.1,(fderiv ℝ f z.1) ∘L z.2)
  have hG : ContDiff ℝ ∞ G := (β.contDiff.comp contDiff_snd).smul ((hf.comp contDiff_fst).prodMk
    (((hf.fderiv_right (m := ∞) (by simp)).comp contDiff_fst).clm_comp contDiff_snd))
  have cG : HasCompactSupport G := by
    apply HasCompactSupport.intro (hc.prod β.hasCompactSupport)
    rintro ⟨x,A⟩ h
    change (x,A) ∉ tsupport f ×ˢ tsupport (β : (E →L[ℝ] E) → ℝ) at h
    by_cases hx : x ∈ tsupport f
    · have outside : A ∉ tsupport (β : (E →L[ℝ] E) → ℝ) := fun ha => h ⟨hx,ha⟩
      simp [G,image_eq_zero_of_notMem_tsupport outside]
    · simp [G,image_eq_zero_of_notMem_tsupport hx,fderiv_of_notMem_tsupport ℝ hx]
  refine ⟨G,hG,cG,fun x => ?_⟩
  let W := compactFlow G hG cG (x,ContinuousLinearMap.id ℝ E)
  have w0 : W 0=(x,ContinuousLinearMap.id ℝ E) := (compactFlow_spec ..).1
  have dw t : HasDerivAt W (G (W t)) t := (compactFlow_spec ..).2 t
  have beta t (ht : t ∈ Icc (0:ℝ) 1) : β (W t).2=1 := by
    apply β.one_of_mem_closedBall
    change dist (W t).2 0 ≤ Real.exp K
    rw [dist_zero_right]
    have bd s (_ : s ∈ Ico (0:ℝ) 1) : ‖(G (W s)).2‖ ≤ (K:ℝ)*‖(W s).2‖+0 := by
      change ‖β (W s).2 • ((fderiv ℝ f (W s).1) ∘L (W s).2)‖ ≤ _
      rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg β.nonneg,add_zero]
      exact (mul_le_of_le_one_left (norm_nonneg _) β.le_one).trans
        (((fderiv ℝ f (W s).1).opNorm_comp_le _).trans
          (mul_le_mul_of_nonneg_right (norm_fderiv_le_of_lipschitz ℝ hk) (norm_nonneg _)))
    have dM t : HasDerivAt (fun s => (W s).2) (G (W t)).2 t := (dw t).snd
    have hh := norm_le_gronwallBound_of_norm_deriv_right_le (a := 0) (b := 1)
      (fun t _ => (dM t).continuousAt.continuousWithinAt)
      (fun t _ => (dM t).hasDerivWithinAt) (δ := 1)
      (by rw [w0]; exact ContinuousLinearMap.norm_id_le) bd t ht
    rw [gronwallBound_ε0,one_mul,sub_zero] at hh
    exact hh.trans (Real.exp_le_exp.mpr (mul_le_of_le_one_right K.coe_nonneg ht.2))
  have d t (ht : t ∈ Icc (0:ℝ) 1) :
      HasDerivAt W (f (W t).1, fderiv ℝ f (W t).1 ∘L (W t).2) t := by
    simpa only [G,beta t ht,one_smul] using dw t
  have same t (ht : t ∈ Icc (0:ℝ) 1) : (W t).1=compactFlow f hf hc x t := by
    have h := ode_dist hk _ _ (fun s hs => (d s hs).fst) (fun s _ => (compactFlow_spec f hf hc x).2 s) ht
    rw [w0,(compactFlow_spec f hf hc x).1] at h
    simpa [sub_eq_zero] using h
  apply compactFlow_endpoint_derivative f hf hc hk x (fun t => (W t).2) (congrArg Prod.snd w0)
  intro t ht
  rw [← same t ht]
  exact (d t ht).snd
end

universe u
/-- Time one of a compactly supported smooth ODE is Cⁿ for every finite n.
Induction applies the preceding tangent-lift construction at each order. -/
theorem compactFlow_endpoint_smooth (n : ℕ) :
    ∀ {E : Type u} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
      (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f),
      ContDiff ℝ n (fun x => compactFlow f hf hc x 1) := by
  induction n with
  | zero =>
    intro E _ _ _ f hf hc
    exact contDiff_zero.mpr (compactFlow_endpoint_continuous f hf hc)
  | succ n ih =>
    intro E _ _ _ f hf hc
    obtain ⟨G,hG,cG,der⟩ := compactFlow_endpoint_jet f hf hc
    rw [Nat.cast_succ,contDiff_succ_iff_fderiv]
    refine ⟨fun x => (der x).differentiableAt,by simp,?_⟩
    rw [show fderiv ℝ (fun x => compactFlow f hf hc x 1)=
      (fun x => (compactFlow G hG cG (x,ContinuousLinearMap.id ℝ E) 1).2) from funext fun x => (der x).fderiv]
    exact ((ih G hG cG).comp (contDiff_id.prodMk contDiff_const)).snd


/-- The global solution of a smooth compactly supported autonomous ODE
depends jointly smoothly on time and initial state. Rescaling time makes
each local time chart the time-one endpoint of another compactly supported ODE. -/
theorem compactFlow_smooth {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    (f : E → E) (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) :
    ContDiff ℝ ∞ (fun z : ℝ × E => compactFlow f hf hc z.2 z.1) := by
  apply contDiff_infty.mpr
  intro n
  apply contDiff_iff_contDiffAt.mpr
  intro x
  let β : ContDiffBump x.1 := ⟨1,2,one_pos,by norm_num⟩
  let G := fun z : ℝ × E => ((0:ℝ),(β z.1*z.1) • f z.2)
  have hg : ContDiff ℝ ∞ G := contDiff_const.prodMk (((β.contDiff.comp contDiff_fst).mul contDiff_fst).smul (hf.comp contDiff_snd))
  have cg : HasCompactSupport G := by
    apply HasCompactSupport.intro (β.hasCompactSupport.prod hc)
    intro z hz
    change z ∉ tsupport (β : ℝ → ℝ) ×ˢ tsupport f at hz
    by_cases h : z.1 ∈ tsupport (β : ℝ → ℝ)
    · have outside : z.2 ∉ tsupport f := fun g => hz ⟨h,g⟩
      simp [G,image_eq_zero_of_notMem_tsupport outside]
    · simp [G,image_eq_zero_of_notMem_tsupport h]
  apply ((compactFlow_endpoint_smooth n G hg cg).snd.contDiffAt (x := x)).congr_of_eventuallyEq
  filter_upwards [continuous_fst.continuousAt (x := x) β.eventuallyEq_one] with z hβ
  let W := compactFlow G hg cg z
  have w0 : W 0=z := (compactFlow_spec ..).1
  have dw t : HasDerivAt W (G (W t)) t := (compactFlow_spec ..).2 t
  have dtime t : HasDerivAt (fun s => (W s).1) 0 t := (dw t).fst
  have time t : (W t).1=z.1 := by
    have eq := is_const_of_deriv_eq_zero (fun t => (dtime t).differentiableAt) (fun t => (dtime t).deriv) t 0
    simpa [w0] using eq
  let F := fun x => z.1 • f x
  obtain ⟨k,hk⟩ := ContDiff.lipschitzWith_of_hasCompactSupport ((hc.smul_left : HasCompactSupport F))
    (hf.const_smul z.1) (by simp)
  have d₁ t : HasDerivAt (fun s => (W s).2) (F (W t).2) t := by
    have hh : HasDerivAt (fun s => (W s).2) (G (W t)).2 t := (dw t).snd
    change β z.1=1 at hβ
    simpa only [G,F,time,hβ,one_mul] using hh
  let Y := fun t => compactFlow f hf hc z.2 (z.1*t)
  have d₂ t : HasDerivAt Y (F (Y t)) t := by
    have hh := ((compactFlow_spec f hf hc z.2).2 (z.1*t)).scomp t ((hasDerivAt_id t).const_mul z.1)
    simpa [Y,F,Function.comp_def] using hh
  have H := ode_dist hk _ _ (fun t _ => d₁ t) (fun t _ => d₂ t) (right_mem_Icc.mpr zero_le_one)
  rw [w0,show Y 0=z.2 by simp [Y,(compactFlow_spec f hf hc z.2).1]] at H
  apply Eq.symm
  simpa [sub_eq_zero,Y] using H

end PreferenceLearning
