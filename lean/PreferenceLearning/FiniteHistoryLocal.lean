import PreferenceLearning.FiniteHistoryFlow

namespace PreferenceLearning
open Finset Set Filter Metric
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

private theorem physical_mean_trap {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) (hz : IsDpoFixed P ρ τ z z) {ε C : ℝ} (hε : 0 < ε) (hC : 0 ≤ C) (m : ℝ) (hm : 1 ≤ m) :
    ∃ η > 0, ∃ T₀ ≥ 0, ∀ T ≥ T₀, ∀ (μ : ℝ → Pool ι) (e : ℝ → ι → ℝ),
      (∀ t ≥ 0, ‖e t‖ ≤ C/(m+t)) →
      (∀ t ≥ 0, HasDerivAt (fun u => (μ u).mass)
        ((m+t)⁻¹ • ((dpoResponse P hP ρ τ (μ t)).mass-(μ t).mass+e t)) t) →
      ‖(μ T).mass-z.mass‖ < η →
      (∀ t ≥ T, ‖(μ t).mass-z.mass‖ < ε) ∧ Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass) := by
  obtain ⟨r,a,b,B,ha,hb,hB,norms,drift⟩ := dpo_history_lyapunov hP ρ z hτ hz
  let L := hessianCoordinates z r
  let R := min B (a*ε/2)
  have hR : 0 < R := lt_min hB (by positivity)
  let T₀ := 4*b*C/R
  have hT₀ : 0 ≤ T₀ := by dsimp [T₀]; positivity
  refine ⟨R/b,div_pos hR hb,T₀,hT₀,fun T hT μ e err hd init => ?_⟩
  let d := fun t => (μ t).mass-z.mass
  let v := fun t => (dpoResponse P hP ρ τ (μ t)).mass-(μ t).mass
  let V := fun t => ‖L (d t)‖^2
  let V' := fun t => 2*inner ℝ (L (d t)) (L (v t+e t))/(m+t)
  have der t (ht : 0 ≤ t) : HasDerivAt V (V' t) t := by
    convert (L.hasFDerivAt.comp_hasDerivAt t ((hd t ht).sub_const z.mass)).norm_sq using 1
    simp only [V',d,v,map_smul,inner_smul_right,Function.comp_apply]
    ring
  have vbd t (ht : 0 ≤ t) (near : ‖L (d t)‖ ≤ R) :
      (m+t)*V' t ≤ -(3/2)*V t + 2*‖L (d t)‖*(b*‖e t‖) := by
    have neg := drift (μ t) (near.trans (min_le_left _ _))
    have bd := (real_inner_le_norm (L (d t)) (L (e t))).trans
      (mul_le_mul_of_nonneg_left (norms _).2 (norm_nonneg _))
    dsimp only [V',V]
    rw [show (m+t)*(2*inner ℝ (L (d t)) (L (v t+e t))/(m+t)) = 2*inner ℝ (L (d t)) (L (v t+e t)) by field_simp [show m+t≠0 by linarith],map_add,inner_add_right]
    linarith
  have inside t (ht : T ≤ t) : ‖L (d t)‖ ≤ R := by
    have trap : V t ≤ R^2 := by
      apply image_le_of_deriv_right_lt_deriv_boundary (f := V) (f' := V') (B := fun _ => R^2)
        (B' := fun _ => 0) (a := T) (b := t)
        (fun u hu => (der u (hT₀.trans (hT.trans hu.1))).continuousAt.continuousWithinAt)
        (fun u hu => (der u (hT₀.trans (hT.trans hu.1))).hasDerivWithinAt) _ (fun u => hasDerivAt_const u _) _ ⟨ht,le_rfl⟩
      · have near : ‖L (d T)‖ < R := ((norms _).2).trans_lt (by
          simpa [d,mul_comm] using (lt_div_iff₀ hb).mp init)
        exact pow_le_pow_left₀ (norm_nonneg _) near.le 2
      · intro u hu he
        have ht' := hT₀.trans (hT.trans hu.1)
        have ht1 : 0 < m+u := by linarith
        change ‖L (d u)‖^2=R^2 at he
        have eq : ‖L (d u)‖=R := by nlinarith [norm_nonneg (L (d u))]
        have late := (div_le_iff₀ hR).mp (hT.trans hu.1)
        have eb := (le_div_iff₀ ht1).mp (err u ht')
        have tmp : 4*b*‖e u‖ ≤ R := by
          apply (mul_le_mul_iff_of_pos_right ht1).mp
          nlinarith only [mul_le_mul_of_nonneg_left eb (show 0 ≤ 4*b by positivity),late,mul_nonneg (show 0 ≤ m by linarith) hR.le]
        have h := vbd u ht' eq.le
        change (m+u)*V' u ≤ -(3/2)*‖L (d u)‖^2+_ at h
        rw [eq] at h
        exact neg_of_mul_neg_right (a := m+u) (by nlinarith only [h,mul_le_mul_of_nonneg_left tmp hR.le,sq_pos_of_pos hR]) ht1.le
    change ‖L (d t)‖^2 ≤ R^2 at trap
    nlinarith [norm_nonneg (L (d t))]
  refine ⟨fun t ht => ?_,?_⟩
  · have lt : a*‖d t‖ < a*ε := by
      have low := (norms (d t)).1
      linarith [inside t ht,show R ≤ a*ε/2 from min_le_right ..,mul_pos ha hε]
    exact lt_of_mul_lt_mul_left lt ha.le
  let D := 2*R*b*C
  let G := fun t => (m+t)*V t-D*Real.log (m+t)
  have dG t (ht : 0 ≤ t) := (((hasDerivAt_id t).const_add m).mul (der t ht)).sub
    ((((hasDerivAt_id t).const_add m).log (show m+t≠0 by linarith)).const_mul D)
  have mon : AntitoneOn G (Ici T) := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici T)
    (fun u hu => (dG u (hT₀.trans (hT.trans hu))).continuousAt.continuousWithinAt)
    (fun u hu => (dG u (hT₀.trans (hT.trans (interior_subset hu)))).hasDerivWithinAt)
    (fun u hu => by
      have ht : T ≤ u := interior_subset hu
      have hu₀ := hT₀.trans (hT.trans ht)
      have vd := vbd u hu₀ (inside u ht)
      have bder : 2*‖L (d u)‖*(b*‖e u‖) ≤ D/(m+u) := calc
        _ ≤ 2*R*(b*(C/(m+u))) := by gcongr <;> first | exact inside u ht | exact err u hu₀
        _ = _ := by dsimp [D]; ring
      change 1*V u+(m+u)*V' u-D*(1/(m+u)) ≤ 0
      have hv : 0 ≤ V u := sq_nonneg _
      rw [show D*(1/(m+u))=D/(m+u) by ring]
      linarith)
  have top := tendsto_atTop_add_const_left atTop m tendsto_id
  have hl := Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp top
  have hc := (tendsto_inv_atTop_zero.comp top).const_mul (G T)
  have lim : Tendsto (fun t => (G T+D*Real.log (m+t))/(m+t)) atTop (𝓝 0) := by
    simpa [Function.comp_def,add_div,div_eq_mul_inv,add_mul,mul_assoc] using hc.add (hl.const_mul D)
  have hlim : Tendsto V atTop (𝓝 0) := squeeze_zero' (.of_forall fun t => sq_nonneg _)
    ((eventually_ge_atTop T).mono fun t ht => by
      apply (le_div_iff₀ (show 0 < m+t by linarith [hT₀.trans (hT.trans ht)])).mpr
      have h := mon self_mem_Ici ht ht
      change (m+t)*V t-D*Real.log (m+t) ≤ G T at h
      linarith) lim
  have ld : Tendsto (fun t => ‖L (d t)‖) atTop (𝓝 0) := by
    simpa [V,Function.comp_def,Real.sqrt_sq_eq_abs] using Real.continuous_sqrt.continuousAt.tendsto.comp hlim
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  apply squeeze_zero (fun t => norm_nonneg _) (fun t => (le_div_iff₀ ha).mpr (by
    simpa [mul_comm] using (norms (d t)).1))
  simpa using ld.div_const a

/-- Physical state, with the sup norm on the three coordinate blocks. -/
abbrev HistoryState (ι : Type*) := RewardState ι × (ι → ℝ)

private theorem equilibrium_values {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ : ℝ} (hz : IsDpoFixed P ρ τ z z) :
    rewardGradient P z (historyFit hP z)=0 ∧ (softmax (targetLogits ρ τ (historyFit hP z))).mass=z.mass := by
  have h : IsFit P z (historyFit hP z) := (weighted_ranking P hP z).exists.choose_spec.2.2.1
  refine ⟨funext (gradient_zero_iff.mpr h),?_⟩
  obtain ⟨s,hs,eq⟩ := hz
  rw [targetLogits,softmax_center]
  change (response ρ τ _).mass=_
  rw [← dpo_response_eq_fit hP ρ z τ h,dpo_response_eq_fit hP ρ z τ hs,eq]

private theorem neighborhood_estimates {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z) (m : ℝ) (hm : 1 ≤ m) :
    let s := historyFit hP z
    let Z := targetLogits ρ τ s
    let w₀ : HistoryState ι := ((s,Z),z.mass)
    ∃ δ > 0, ∃ C ≥ 0, ∃ K ≥ 0, ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ),
      IsRlhfHistory P ρ τ α μ r x m → (∑ i,r 0 i)=0 →
      let w := fun t => ((r t,x t),(μ t).mass)
      ‖w 0-w₀‖ < δ → ∀ t ≥ 0,
      ‖w t-w₀‖ ≤ ‖w 0-w₀‖*Real.exp (K*t) ∧
      ‖r t-historyFit hP (μ t)‖ ≤ C/(1+t) ∧ ‖x t-targetLogits ρ τ (historyFit hP (μ t))‖ ≤ C/(1+t) ∧
      ‖(softmax (x t)).mass-(dpoResponse P hP ρ τ (μ t)).mass‖ ≤ C/(1+t) := by
  classical
  intro s Z w₀
  obtain ⟨i,_,mi⟩ := exists_min_image Finset.univ z.mass univ_nonempty
  let b := z.mass i/2
  have hb : 0 < b := half_pos (z.positive _)
  let N := ‖w₀‖+1
  have hN : 0 ≤ N := by dsimp [N]; positivity
  obtain ⟨R,X,b',hR,hX,_,confinement⟩ := finite_history_confinement_uniform P hP ρ (τ := τ) hα hN hb m hm
  obtain ⟨C,hC,track⟩ := finite_history_tracking_uniform hP ρ hτ hα hN hb m hm
  let F := fun w : HistoryState ι =>
    (((fun i => -α*(4*w.2 i*∑ j,w.2 j*(link (w.1.1 i-w.1.1 j)-P i j))),
      targetLogits ρ τ w.1.1-w.1.2), (softmax w.1.2).mass-w.2)
  have sm : ContDiff ℝ 1 F := by
    unfold F targetLogits center softmax link
    fun_prop (disch := intros; first | positivity | exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  let S := max ‖w₀‖ (max R (max X 1))
  obtain ⟨K,lip⟩ := sm.contDiffOn.exists_lipschitzOnWith (s := Metric.closedBall 0 S)
    (by norm_num) (convex_closedBall _ _) (isCompact_closedBall _ _)
  have zero : F w₀=0 := by
    obtain ⟨gr,pol⟩ := equilibrium_values hP ρ z hz
    change (((-α) • rewardGradient P z (historyFit hP z),Z-Z),(softmax Z).mass-z.mass)=0
    simp [gr,show (softmax Z).mass=z.mass from pol]
  refine ⟨min 1 b,lt_min one_pos hb,C,hC,(K:ℝ),K.coe_nonneg,fun μ r x hd hc near => ?_⟩
  let w := fun t => ((r t,x t),(μ t).mass)
  have n0 : ‖w 0‖ ≤ N := (norm_le_norm_sub_add (w 0) w₀).trans (by
    dsimp [N]; linarith [near.trans_le (min_le_left ..)])
  have r0 : ‖r 0‖ ≤ N := (norm_fst_le (w 0).1).trans ((norm_fst_le (w 0)).trans n0)
  have x0 : ‖x 0‖ ≤ N := (norm_snd_le (w 0).1).trans ((norm_fst_le (w 0)).trans n0)
  have b0 j : b ≤ (μ 0).mass j := by
    have e : |(μ 0).mass j-z.mass j| ≤ ‖w 0-w₀‖ := (norm_le_pi_norm ((μ 0).mass-z.mass) j).trans (norm_snd_le (w 0-w₀))
    have ej := (abs_le.mp e).1
    have h := near.trans_le (min_le_right ..)
    dsimp [b] at *; linarith [mi j (mem_univ _)]
  have box := confinement μ r x hd hc r0 x0 b0
  have bounded t (ht : 0 ≤ t) : w t ∈ Metric.closedBall 0 S := by
    rw [Metric.mem_closedBall,dist_zero_right]
    change max (max ‖r t‖ ‖x t‖) ‖(μ t).mass‖ ≤ S
    have pnorm : ‖(μ t).mass‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun j => by
      rw [Real.norm_eq_abs,abs_of_pos ((μ t).positive _),← (μ t).total]
      exact single_le_sum (fun l _ => ((μ t).positive l).le) (mem_univ _)
    dsimp [S]
    exact (max_le (max_le ((box t ht).1.trans (le_max_left _ _))
      ((box t ht).2.1.trans ((le_max_left _ _).trans (le_max_right _ _))))
      (pnorm.trans ((le_max_right _ _).trans (le_max_right _ _)))).trans (le_max_right _ _)
  let v := fun t => ((F (w t)).1,(m+t)⁻¹ • (F (w t)).2)
  have dw t (ht : 0 ≤ t) : HasDerivAt w (v t) t := by
    apply HasDerivAt.prodMk
    · apply HasDerivAt.prodMk
      · exact hasDerivAt_pi.mpr fun j => (hd t ht j).1
      · exact hasDerivAt_pi.mpr fun j => (hd t ht j).2.1
    · apply hasDerivAt_pi.mpr; intro j
      simpa [v,F,w,div_eq_mul_inv,mul_comm] using (hd t ht j).2.2
  have fv t (ht : 0 ≤ t) : ‖v t‖ ≤ (K:ℝ)*‖w t-w₀‖+0 := by
    have le := lip.dist_le_mul _ (bounded t ht) w₀ (by simp [S])
    rw [zero,dist_zero_right,dist_eq_norm] at le
    have h : ‖v t‖ ≤ ‖F (w t)‖ := by
      change max _ _ ≤ max _ _
      apply max_le_max le_rfl
      rw [norm_smul,Real.norm_eq_abs,abs_of_pos (by positivity)]
      exact (mul_le_mul_of_nonneg_right (inv_le_one_of_one_le₀ (by linarith)) (norm_nonneg _)).trans_eq (one_mul _)
    simpa using h.trans le
  intro t ht
  have normbd := norm_le_gronwallBound_of_norm_deriv_right_le (f := fun u => w u-w₀) (f' := v)
    (a := 0) (b := t) (δ := ‖w 0-w₀‖) (K := K) (ε := 0)
    (fun u hu => ((dw u hu.1).sub_const w₀).continuousAt.continuousWithinAt)
    (fun u hu => ((dw u hu.1).sub_const w₀).hasDerivWithinAt) le_rfl (fun u hu => fv u hu.1) t ⟨ht,le_rfl⟩
  exact ⟨by simpa only [sub_zero,gronwallBound_ε0] using normbd,track μ r x hd hc r0 x0 b0 t ht⟩


private theorem fit_targets_near {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    (τ : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ b > 0, ∀ q : Pool ι, ‖q.mass-z.mass‖ < b →
      ‖historyFit hP q-historyFit hP z‖ < ε ∧
      ‖targetLogits ρ τ (historyFit hP q)-targetLogits ρ τ (historyFit hP z)‖ < ε := by
  have spec (q : Pool ι) : (∑ i,historyFit hP q i)=0 ∧ IsFit P q (historyFit hP q) :=
    ⟨(weighted_ranking P hP q).exists.choose_spec.1,(weighted_ranking P hP q).exists.choose_spec.2.2.1⟩
  obtain ⟨g,hg,hgz,agree,_⟩ := fit_smooth_implicit hP z _ (spec z).2 (spec z).1
  have tgt : Continuous (targetLogits ρ τ) := by unfold targetLogits center; fun_prop
  have nb := ((hg.continuousAt.eventually (ball_mem_nhds _ hε)).and
    ((tgt.continuousAt.comp hg.continuousAt).eventually (ball_mem_nhds _ hε))).and agree
  obtain ⟨b,hb,hball⟩ := Metric.eventually_nhds_iff.mp nb
  refine ⟨b,hb,fun q hq => ?_⟩
  obtain ⟨⟨near,tar⟩,cent,fit⟩ := hball (by simpa [dist_eq_norm] using hq)
  have eq := centered_fit_unique (fit _ rfl) (spec q).2 cent (spec q).1
  simpa only [mem_ball,dist_eq_norm,hgz,eq,Function.comp_apply] using And.intro near tar

/-- Local asymptotic stability for the physical-time finite-speed history flow.
For each requested state tolerance, a neighborhood of the centered equilibrium
stays within that tolerance and is attracted to the equilibrium. -/
theorem finite_history_local_asymptotic {P : ι → ι → ℝ} (hP : Admissible P) (ρ z : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z)
    (m : ℝ := 1) (hm : 1 ≤ m := by norm_num) :
    let w₀ : HistoryState ι := ((historyFit hP z,targetLogits ρ τ (historyFit hP z)),z.mass)
    ∀ ε > 0, ∃ δ > 0, ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ),
      IsRlhfHistory P ρ τ α μ r x m → (∑ i,r 0 i)=0 →
      let w := fun t => ((r t,x t),(μ t).mass)
      ‖w 0-w₀‖ < δ →
        (∀ t ≥ 0, ‖w t-w₀‖ < ε) ∧ Tendsto w atTop (𝓝 w₀) := by
  intro w₀ ε hε
  obtain ⟨δ₀,hδ₀,C,hC,K,hK,est⟩ := neighborhood_estimates hP ρ z hτ hα hz m hm
  obtain ⟨b,hb,fitNear⟩ := fit_targets_near hP ρ z τ (half_pos hε)
  obtain ⟨η,hη,T₀,hT₀,trap⟩ := physical_mean_trap hP ρ z hτ hz (lt_min hb hε) (mul_nonneg (by linarith : 0 ≤ m) hC) m hm
  have decay : Tendsto (fun t : ℝ => C/(1+t)) atTop (𝓝 0) := by
    simpa [div_eq_mul_inv] using (tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)).const_mul C
  obtain ⟨T',small⟩ := eventually_atTop.mp (decay.eventually (gt_mem_nhds (half_pos hε)))
  let T := max T' T₀
  have pos : 0 ≤ T := hT₀.trans (le_max_right ..)
  let δ := min δ₀ (min ε η / Real.exp (K*T))
  have hδ : 0 < δ := lt_min hδ₀ (div_pos (lt_min hε hη) (Real.exp_pos _))
  refine ⟨δ,hδ,fun μ r x hd hc close => ?_⟩
  let w := fun t => ((r t,x t),(μ t).mass)
  have bounds := est μ r x hd hc (close.trans_le (min_le_left ..))
  have early t (ht : 0 ≤ t) (hle : t ≤ T) : ‖w t-w₀‖ < min ε η := by
    have v := (bounds t ht).1
    have le := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hle hK)
    have init := (lt_div_iff₀ (Real.exp_pos (K*T))).mp (close.trans_le (min_le_right ..))
    exact v.trans_lt ((mul_le_mul_of_nonneg_left le (norm_nonneg (w 0-w₀))).trans_lt init)
  let e := fun t => (softmax (x t)).mass-(dpoResponse P hP ρ τ (μ t)).mass
  have init : ‖(μ T).mass-z.mass‖ < η := (norm_snd_le (w T-w₀)).trans_lt
    ((early T pos le_rfl).trans_le (min_le_right ..))
  obtain ⟨near,μlim⟩ := trap T (le_max_right ..) μ e (fun t ht => ((bounds t ht).2.2.2).trans (by
      rw [div_le_div_iff₀ (show 0 < 1+t by linarith) (show 0 < m+t by linarith)]
      nlinarith only [mul_nonneg (mul_nonneg (sub_nonneg.mpr hm) hC) ht]))
    (fun t ht => hasDerivAt_pi.mpr fun i => by
      convert (hd t ht i).2.2 using 1
      dsimp [e]
      ring) init
  obtain ⟨rlim,xlim,_⟩ := finite_history_limits_of_mean_with_mass hP ρ z hτ hα hz μ r x m hm hd hc μlim
  refine ⟨fun t ht => ?_,(rlim.prodMk_nhds xlim).prodMk_nhds μlim⟩
  rcases le_total t T with le|le
  · exact (early t ht le).trans_le (min_le_left ..)
  have muNear := near t le
  have fit := fitNear (μ t) (muNear.trans_le (min_le_left ..))
  have tiny := small t ((le_max_left T' T₀).trans le)
  have rate := (bounds t ht).2
  change max (max ‖r t-historyFit hP z‖ ‖x t-targetLogits ρ τ (historyFit hP z)‖) ‖(μ t).mass-z.mass‖ < ε
  refine max_lt (max_lt ?_ ?_) (muNear.trans_le (min_le_right ..))
  · linarith [norm_sub_le_norm_sub_add_norm_sub (r t) (historyFit hP (μ t)) (historyFit hP z),fit.1,rate.1]
  · linarith [norm_sub_le_norm_sub_add_norm_sub (x t) (targetLogits ρ τ (historyFit hP (μ t)))
      (targetLogits ρ τ (historyFit hP z)),fit.2,rate.2.1]


/-- Both conclusions of the finite-speed history proposition, with the unique
equilibrium constructed from the model parameters. The local conclusion holds
at each fixed starting clock (initial history mass m ≥ 1). The global policy
conclusion allows every reward and logit representative. -/
theorem finite_history_inherits_dpo {P : ι → ι → ℝ} (hP : Admissible P) (ρ : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) :
    ∃ z : Pool ι, IsDpoFixed P ρ τ z z ∧ (∀ q : Pool ι, IsDpoFixed P ρ τ q q → q=z) ∧
      (∀ m ≥ 1, IsRlhfHistory P ρ τ α (fun _ => z) (fun _ => historyFit hP z)
        (fun _ => targetLogits ρ τ (historyFit hP z)) m) ∧
      (∀ m ≥ 1, ∀ ε > 0, ∃ δ > 0, ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ),
        IsRlhfHistory P ρ τ α μ r x m → (∑ i,r 0 i)=0 →
        let w := fun t => ((r t,x t),(μ t).mass)
        let w₀ : HistoryState ι := ((historyFit hP z,targetLogits ρ τ (historyFit hP z)),z.mass)
        ‖w 0-w₀‖ < δ → (∀ t ≥ 0, ‖w t-w₀‖ < ε) ∧ Tendsto w atTop (𝓝 w₀)) ∧
      ((∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass)) →
        ∀ (μ₀ : Pool ι) (r₀ x₀ : ι → ℝ),
        (∃ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), μ 0=μ₀ ∧ r 0=r₀ ∧ x 0=x₀ ∧ IsRlhfHistory P ρ τ α μ r x) ∧
        ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), μ 0=μ₀ → r 0=r₀ → x 0=x₀ → IsRlhfHistory P ρ τ α μ r x →
          Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass) ∧ Tendsto (fun t => (softmax (x t)).mass) atTop (𝓝 z.mass)) := by
  obtain ⟨z,hz,uniq⟩ := dpo_on_policy_target P hP ρ hτ
  refine ⟨z,hz,uniq,?_,fun m hm => finite_history_local_asymptotic hP ρ z hτ hα hz m hm,
    fun attract μ₀ r₀ x₀ => finite_history_policy_from_any_start hP ρ z μ₀ hτ hα hz attract r₀ x₀⟩
  intro m _ t _ i
  obtain ⟨gr,pol⟩ := equilibrium_values hP ρ z hz
  have gr' := congrFun gr i
  have pol' := congrFun pol i
  simp only [gr',Pi.zero_apply,mul_zero,pol',sub_self,zero_div]
  exact ⟨hasDerivAt_const _ _,hasDerivAt_const _ _,hasDerivAt_const _ _⟩

end PreferenceLearning
