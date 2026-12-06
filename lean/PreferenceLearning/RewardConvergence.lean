import PreferenceLearning.RewardFlow
import PreferenceLearning.RewardDissipation

namespace PreferenceLearning
open Finset Set Filter Metric
open scoped Topology
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- If all the pools visited by a sampling rule have one fitted reward, the
coupled reward and policy-logit errors converge exponentially from any finite
start with the same reward centering. The constants can depend on the start. -/
theorem rlhf_common_fit_convergence (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (sample : (ι → ℝ) → Pool ι)
    (hS : Continuous (fun x => (sample x).mass)) (s : ι → ℝ) (fit : ∀ x,IsFit P (sample x) s)
    (w : ℝ → RewardState ι) (hd : ∀ t, HasDerivAt w (rlhfField P ρ τ α sample (w t)) t)
    (hc₀ : ∑ i,(w 0).1 i = ∑ i,s i) :
    ∃ k > 0, ∃ weight > 0, ∀ t ≥ 0,
      (∑ i,((w t).1 i-s i)^2) + weight*(∑ i,((w t).2 i-targetLogits ρ τ s i)^2) ≤
      Real.exp (-k*t)*((∑ i,((w 0).1 i-s i)^2)+weight*(∑ i,((w 0).2 i-targetLogits ρ τ s i)^2)) := by
  let d := fun t => (w t).1-s
  let X := targetLogits ρ τ s
  let y := fun t => (w t).2-X
  let μ := fun t => sample (w t).2
  let g := fun t => rewardGradient P (μ t) (w t).1
  let S := fun t => ∑ i,(d t i)^2
  let U := fun t => ∑ i,(y t i)^2
  have dd t i : HasDerivAt (fun u => d u i) (-α*g t i) t :=
    (hasDerivAt_pi.mp (hd t).fst i).sub_const (s i)
  have sumder t : HasDerivAt (fun u => ∑ i,d u i) 0 t := by
    simpa only [← mul_sum,g,reward_gradient_sum _ hP,mul_zero] using
      HasDerivAt.fun_sum (u := univ) (fun i _ => dd t i)
  have cent t : ∑ i,d t i=0 := by
    have h := is_const_of_deriv_eq_zero (fun t => (sumder t).differentiableAt) (fun t => (sumder t).deriv) t 0
    simpa [d,sum_sub_distrib,hc₀] using h
  have tgt t i : targetLogits ρ τ (w t).1 i-X i=d t i/τ := by
    have c := cent t
    simp only [d,Pi.sub_apply,sum_sub_distrib,sub_eq_zero] at c
    simp [X,targetLogits,center,d,sum_add_distrib,← sum_div,c,sub_div]
  have dy t i : HasDerivAt (fun u => y u i) (d t i/τ-y t i) t := by
    convert (hasDerivAt_pi.mp (hd t).snd i).sub_const (X i) using 1
    change d t i/τ-((w t).2 i-X i) = targetLogits ρ τ (w t).1 i-(w t).2 i
    rw [← tgt]; ring
  let G := fun t => ∑ i,d t i*g t i
  have ds t : HasDerivAt S (-2*α*G t) t := by
    convert HasDerivAt.fun_sum (u := univ) (fun i _ => (dd t i).pow 2) using 1
    simp only [G,mul_sum]; apply sum_congr rfl; intros; ring
  have mono : Antitone S := antitone_of_deriv_nonpos (fun t => (ds t).differentiableAt) fun t => by
    rw [(ds t).deriv]; exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (reward_dissipative P _ s _ (fit _))
  let M := Real.sqrt (S 0)
  have SM : M^2 = S 0 := Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg _)
  have bd t (ht : 0 ≤ t) i : |d t i| ≤ M := by
    have h := (single_le_sum (s := univ) (fun j _ => sq_nonneg (d t j)) (mem_univ i)).trans (mono ht)
    have hp : 0 ≤ M := Real.sqrt_nonneg _
    exact abs_le.mpr ⟨by nlinarith,by nlinarith⟩
  let B := ‖y 0‖+M/τ+1
  have mp : 0 ≤ M := Real.sqrt_nonneg _
  have bp : 0 < B := by dsimp [B]; positivity
  have extent t (ht : 0 ≤ t) : (w t).2 ∈ closedBall X B := by
    rw [mem_closedBall_iff_norm]
    apply (pi_norm_le_iff_of_nonneg bp.le).mpr
    intro i
    change |y t i| ≤ B
    have side (sign : ℝ) (hsign : |sign|=1) : sign*y t i ≤ B := by
      have dx u := (dy u i).const_mul sign
      apply image_le_of_deriv_right_lt_deriv_boundary (f := fun u => sign*y u i)
        (B := fun _ => B) (B' := fun _ => 0) (a := 0) (b := t)
        (fun z _ => (dx z).continuousAt.continuousWithinAt)
        (fun z _ => (dx z).hasDerivWithinAt) _ (fun z => hasDerivAt_const z B) _ ⟨ht,le_rfl⟩
      · calc _ ≤ |sign*y 0 i| := le_abs_self _
             _ = |y 0 i| := by rw [abs_mul,hsign,one_mul]
             _ ≤ ‖y 0‖ := norm_le_pi_norm (y 0) i
             _ ≤ _ := by dsimp [B]; linarith [div_nonneg mp hτ.le]
      · intro u hu he
        have le : sign*d u i ≤ M := (le_abs_self _).trans (by simpa [abs_mul,hsign] using bd u hu.1 i)
        change sign*y u i=B at he
        rw [mul_sub,he,← mul_div_assoc]
        have := div_le_div_of_nonneg_right le hτ.le
        dsimp [B]; linarith [norm_nonneg (y 0)]
    exact abs_le.mpr ⟨by linarith [side (-1) (by norm_num)],by simpa using side 1 (by norm_num)⟩
  classical
  let K := closedBall X B
  have neK : K.Nonempty := ⟨X,mem_closedBall_self bp.le⟩
  have existsMin i := (isCompact_closedBall X B).exists_isMinOn neK ((continuous_apply i).comp hS).continuousOn
  choose z hz zm using existsMin
  obtain ⟨i,_,mi⟩ := exists_min_image univ (fun i => (sample (z i)).mass i) univ_nonempty
  let b := (sample (z i)).mass i
  have hb : 0 < b := (sample _).positive _
  have floor t (ht : 0 ≤ t) j : b ≤ (μ t).mass j :=
    (mi j (mem_univ j)).trans (zm j (extent t ht))
  let R := 2*(‖s‖+M)
  have hr : 0 ≤ R := by dsimp [R]; positivity
  have sb i : |s i| ≤ ‖s‖ := norm_le_pi_norm s i
  have sr i j : |s i-s j| ≤ R := (abs_sub ..).trans (by dsimp [R]; linarith [sb i,sb j])
  obtain ⟨k,hk,coercive⟩ := reward_coercive P s hr hb sr
  have curv t (ht : 0 ≤ t) : k*S t ≤ G t := by
    apply coercive _ _ (fit _) (floor t ht) _ (cent t)
    intro i j
    have bound a := abs_le.mp (bd t ht a)
    simp only [d,Pi.sub_apply] at bound
    dsimp [R]; exact abs_le.mpr ⟨by linarith [(abs_le.mp (sb i)).1,(abs_le.mp (sb j)).2,(bound i).1,(bound j).2],
      by linarith [(abs_le.mp (sb i)).2,(abs_le.mp (sb j)).1,(bound i).2,(bound j).1]⟩
  let weight := α*k*τ^2
  let rate := min (α*k) 1
  have hl : 0 < weight := by dsimp [weight]; positivity
  have hrate : 0 < rate := lt_min (mul_pos hα hk) one_pos
  let U' := fun t => ∑ i,2*y t i*(d t i/τ-y t i)
  have du t : HasDerivAt U (U' t) t := by
    convert HasDerivAt.fun_sum (u := univ) (fun i _ => (dy t i).pow 2) using 1
    dsimp [U']; apply sum_congr rfl; intros; ring
  have ud t : U' t ≤ S t/τ^2-U t := by
    simp only [U',S,U,sum_div,← sum_sub_distrib]
    apply sum_le_sum; intro i _
    nlinarith [sq_nonneg (d t i/τ-y t i),show (d t i/τ)^2=(d t i)^2/τ^2 from div_pow ..]
  let E := fun t => S t+weight*U t
  let E' := fun t => -2*α*G t+weight*U' t
  have de t : HasDerivAt E (E' t) t := (ds t).add ((du t).const_mul weight)
  have ed t (ht : 0 ≤ t) : rate*E t+E' t ≤ 0 := by
    have su : 0 ≤ S t := sum_nonneg fun i _ => sq_nonneg _
    have uu : 0 ≤ U t := sum_nonneg fun i _ => sq_nonneg _
    have ident : weight*(S t/τ^2)=α*k*S t := by dsimp [weight]; field_simp
    dsimp only [E,E']
    nlinarith only [mul_le_mul_of_nonneg_left (curv t ht) hα.le,mul_le_mul_of_nonneg_left (ud t) hl.le,ident,
      mul_le_mul_of_nonneg_right (show rate ≤ α*k from min_le_left ..) su,
      mul_le_mul_of_nonneg_right (show rate ≤ 1 from min_le_right ..) (mul_nonneg hl.le uu)]
  let F := fun t => Real.exp (rate*t)*E t
  have deriv t := (((hasDerivAt_id t).const_mul rate).exp).mul (de t)
  have dec : AntitoneOn F (Ici 0) := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
    (fun t _ => (deriv t).continuousAt.continuousWithinAt)
    (fun t _ => (deriv t).hasDerivWithinAt)
    (fun t ht => by
      dsimp; nlinarith only [mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos (rate*t)).le (ed t (interior_subset ht))])
  refine ⟨rate,hrate,weight,hl,fun t ht => ?_⟩
  have hh := dec self_mem_Ici ht ht
  change Real.exp (rate*t)*E t ≤ Real.exp (rate*0)*E 0 at hh
  rw [mul_zero,Real.exp_zero,one_mul] at hh
  rw [neg_mul,Real.exp_neg,inv_mul_eq_div]
  exact (le_div_iff₀ (Real.exp_pos _)).mpr (by simpa [mul_comm,E,S,U,d,y,X] using hh)


/-- Global existence from every centered reward and convergence of both state
variables to a common stationary reward and policy-logit pair. -/
def RlhfGlobalAt (P : ι → ι → ℝ) (ρ : Pool ι) (τ α : ℝ)
    (sample : (ι → ℝ) → Pool ι) (s : ι → ℝ) : Prop :=
  ∀ w₀ : RewardState ι, (∑ i,w₀.1 i)=0 →
    (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (rlhfField P ρ τ α sample (w t)) t) ∧
    ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (rlhfField P ρ τ α sample (w t)) t) →
      Tendsto w atTop (𝓝 (s,targetLogits ρ τ s))

private theorem common_fit_global (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (sample : (ι → ℝ) → Pool ι)
    (hS : ContDiff ℝ 1 (fun x => (sample x).mass)) (s : ι → ℝ) (hs : ∑ i,s i=0)
    (fit : ∀ x,IsFit P (sample x) s) : RlhfGlobalAt P ρ τ α sample s := by
  intro w₀ h₀
  refine ⟨rlhf_global_flow P hP ρ τ α sample hS w₀,fun w hw hd => ?_⟩
  obtain ⟨k,hk,b,hb,dec⟩ := rlhf_common_fit_convergence P hP ρ hτ hα sample hS.continuous s fit w hd
    (by rw [hw,h₀,hs])
  let X := targetLogits ρ τ s
  let S := fun t => ∑ i,((w t).1 i-s i)^2
  let U := fun t => ∑ i,((w t).2 i-X i)^2
  let E := fun t => S t+b*U t
  have limit : Tendsto (fun t : ℝ => Real.exp (-k*t)*E 0) atTop (𝓝 0) := by
    have h := (Real.tendsto_exp_atBot.comp (tendsto_id.const_mul_atTop_of_neg (neg_lt_zero.mpr hk))).mul_const (E 0)
    simpa [Function.comp_def] using h
  have Spos t : 0 ≤ S t := sum_nonneg fun i _ => sq_nonneg _
  have Upos t : 0 ≤ U t := sum_nonneg fun i _ => sq_nonneg _
  have hE : Tendsto E atTop (𝓝 0) := squeeze_zero'
    (Eventually.of_forall fun t => add_nonneg (Spos t) (mul_nonneg hb.le (Upos t)))
    ((eventually_ge_atTop 0).mono fun t ht => dec t ht) limit
  have hU : Tendsto (fun t => E t/b) atTop (𝓝 0) := by simpa using hE.div_const b
  have coord (f : ℝ → ℝ) (v : ℝ) (e : ℝ → ℝ) (he : Tendsto e atTop (𝓝 0))
      (bound : ∀ t,(f t-v)^2 ≤ e t) : Tendsto f atTop (𝓝 v) := by
    have h := squeeze_zero (fun t => sq_nonneg (f t-v)) bound he
    have lim := Real.continuous_sqrt.continuousAt.tendsto.comp h
    apply tendsto_iff_norm_sub_tendsto_zero.mpr
    simpa [Function.comp_def,Real.sqrt_sq_eq_abs,Real.norm_eq_abs] using lim
  apply Filter.Tendsto.prodMk_nhds
  · apply tendsto_pi_nhds.mpr
    intro i
    apply coord _ _ _ hE
    intro t
    exact (single_le_sum (s := univ) (fun j _ => sq_nonneg ((w t).1 j-s j)) (mem_univ i)).trans
      (le_add_of_nonneg_right (mul_nonneg hb.le (Upos t)))
  · apply tendsto_pi_nhds.mpr
    intro i
    apply coord _ _ _ hU
    intro t
    apply (single_le_sum (s := univ) (fun j _ => sq_nonneg ((w t).2 j-X j)) (mem_univ i)).trans
    apply (le_div_iff₀ hb).mpr
    change U t*b ≤ S t+b*U t
    linarith [Spos t]

/-- Both cases of the reward convergence proposition, including pure on-policy
sampling as mixing share zero. -/
theorem rlhf_reward_global (P : ι → ι → ℝ) (hP : Admissible P) (ρ ν : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) :
    (∃ s, IsFit P ν s ∧ RlhfGlobalAt P ρ τ α (fun _ => ν) s) ∧
    (∀ a : ι → ℝ, (∀ i j,link (a i-a j)=P i j) → ∀ ε : ℝ, ∀ h₀ : 0 ≤ ε, ∀ h₁ : ε ≤ 1,
      RlhfGlobalAt P ρ τ α (fun x => mix (softmax x) ν ε h₀ h₁) (center a)) := by
  constructor
  · obtain ⟨s,hs⟩ := (weighted_ranking P hP ν).exists
    exact ⟨s,hs.2.2.1,common_fit_global P hP ρ hτ hα _ contDiff_const s hs.1 (fun _ => hs.2.2.1)⟩
  · intro a ha ε h₀ h₁
    have hn : (Fintype.card ι:ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    apply common_fit_global P hP ρ hτ hα
    · unfold mix softmax
      fun_prop (disch := intro x; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
    · simp [center,sum_sub_distrib,nsmul_eq_mul]; field_simp
      ring
    · intro x
      apply (pool_independent_iff_exact P (center a)).mpr _ _
      simpa [center] using ha

end PreferenceLearning
