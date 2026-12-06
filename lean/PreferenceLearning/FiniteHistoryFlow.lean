import PreferenceLearning.HistoryAttraction

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology NNReal ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Global physical-time existence. The auxiliary variable accumulates policy
mass, so its coordinates increase and its total equals the initial mass plus
elapsed time. Normalizing it recovers the history equation. -/
theorem finite_history_existence (P : ι → ι → ℝ) (hP : Admissible P) (ρ μ₀ : Pool ι)
    (τ α : ℝ) (r₀ x₀ : ι → ℝ) (m : ℝ := 1) (hm : 1 ≤ m := by norm_num) :
    ∃ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ),
      μ 0=μ₀ ∧ r 0=r₀ ∧ x 0=x₀ ∧ IsRlhfHistory P ρ τ α μ r x m := by
  classical
  obtain ⟨B,hs,agree⟩ := smooth_normalize_above (fun i => μ₀.mass i/2) (fun i => half_pos (μ₀.positive i))
  let W := RewardState ι × (ι → ℝ)
  let f := fun w : W => (((-α) • rewardGradient P (B w.2) w.1.1,targetLogits ρ τ w.1.1-w.1.2),
    (softmax w.1.2).mass)
  have sm : ContDiff ℝ 1 f := by
    have mass i : ContDiff ℝ 1 (fun w : W => (B w.2).mass i) :=
      ((contDiff_pi.mp hs i).of_le (by simp)).comp contDiff_snd
    apply ContDiff.prodMk
    · apply ContDiff.prodMk <;> apply contDiff_pi.mpr <;> intro i
      · change ContDiff ℝ 1 (fun w : W => -α*(4*(B w.2).mass i*∑ j,(B w.2).mass j*
          (link (w.1.1 i-w.1.1 j)-P i j)))
        unfold link
        fun_prop (disch := intros; positivity)
      · change ContDiff ℝ 1 (fun w : W => targetLogits ρ τ w.1.1 i-w.1.2 i)
        unfold targetLogits center; fun_prop
    · change ContDiff ℝ 1 (fun w : W => (softmax w.1.2).mass)
      unfold softmax; fun_prop (disch := intro w; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  let c := center (fun i => Real.log (ρ.mass i))
  let D : (ι → ℝ) →L[ℝ] (ι → ℝ) := LinearMap.toContinuousLinearMap {
    toFun := fun r => center (fun i => r i/τ)
    map_add' := by intro x y; ext i; simp [center,add_div,sum_add_distrib]; ring
    map_smul' := by intro a x; ext i; simp [center,mul_div_assoc,← mul_sum,mul_sub] }
  have target r : targetLogits ρ τ r = c+D r := by
    ext i; simp [targetLogits,c,D,center,sum_add_distrib,add_div]; ring
  let C : ℝ≥0 := 1+4*‖α‖₊+‖c‖₊+‖D‖₊
  have growth w : ‖f w‖ ≤ C*(1+‖w‖) := by
    have gc : ‖rewardGradient P (B w.2) w.1.1‖ ≤ 4 :=
      (pi_norm_le_iff_of_nonneg (by norm_num)).mpr (reward_gradient_bound P hP (B w.2) w.1.1)
    have rn : ‖w.1.1‖ ≤ ‖w‖ := (norm_fst_le w.1).trans (norm_fst_le w)
    have xn : ‖w.1.2‖ ≤ ‖w‖ := (norm_snd_le w.1).trans (norm_fst_le w)
    have cn : 1+4*‖α‖+‖c‖+‖D‖ ≤ (C:ℝ)*(1+‖w‖) := by
      change 1+4*‖α‖+‖c‖+‖D‖ ≤ (1+4*‖α‖+‖c‖+‖D‖)*(1+‖w‖)
      nlinarith [mul_nonneg (show 0 ≤ 1+4*‖α‖+‖c‖+‖D‖ by positivity) (norm_nonneg w)]
    change max (max _ _) _ ≤ _
    apply max_le
    · apply max_le
      · rw [norm_smul,norm_neg]
        linarith [mul_le_mul_of_nonneg_left gc (norm_nonneg α),norm_nonneg c,norm_nonneg D]
      · change ‖targetLogits ρ τ w.1.1-w.1.2‖ ≤ _
        rw [target]
        change _ ≤ (1+4*‖α‖+‖c‖+‖D‖)*(1+‖w‖)
        nlinarith [norm_sub_le (c+D w.1.1) w.1.2,norm_add_le c (D w.1.1),D.le_opNorm w.1.1,
          mul_le_mul_of_nonneg_left rn (norm_nonneg D),mul_nonneg (norm_nonneg c) (norm_nonneg w),
          mul_nonneg (norm_nonneg α) (norm_nonneg w),norm_nonneg D,norm_nonneg α]
    · apply (show ‖(softmax w.1.2).mass‖ ≤ 1 from (pi_norm_le_iff_of_nonneg zero_le_one).mpr
        fun i => by
          let p := softmax w.1.2
          change |p.mass i| ≤ 1
          rw [abs_of_pos (p.positive i),← p.total]
          exact single_le_sum (fun j _ => (p.positive j).le) (mem_univ i)).trans
      linarith [norm_nonneg c,norm_nonneg D,norm_nonneg α]
  obtain ⟨w,hw,dw⟩ := linear_growth_flow f sm (C := C) (by dsimp [C]; positivity) growth ((r₀,x₀),m • μ₀.mass)
  let y := fun t => (w t).2
  let r := fun t => (w t).1.1
  let x := fun t => (w t).1.2
  let μ := fun t => B (y t)
  have y0 : y 0 = m • μ₀.mass := by simp [y,hw]
  have dy t i : HasDerivAt (fun u => y u i) ((softmax (x t)).mass i) t := hasDerivAt_pi.mp (dw t).snd i
  have bound t (ht : 0 ≤ t) i : μ₀.mass i ≤ y t i := by
    apply (show μ₀.mass i ≤ y 0 i by rw [y0]; change _ ≤ m*_; nlinarith [mul_le_mul_of_nonneg_right hm (μ₀.positive i).le]).trans
    exact monotone_of_hasDerivAt_nonneg (fun u => dy u i) (fun u => ((softmax _).positive _).le) ht
  have ds t : HasDerivAt (fun u => ∑ i,y u i) 1 t := by
    simpa only [(softmax (x t)).total] using (HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => dy t i))
  have ds' t := (ds t).sub (hasDerivAt_id t)
  have tot t : ∑ i,y t i=m+t := by
    have eq := is_const_of_deriv_eq_zero (fun t => (ds' t).differentiableAt)
      (fun t => by simpa using (ds' t).deriv) t 0
    simpa [y0,Pi.smul_apply,smul_eq_mul,← mul_sum,μ₀.total,sub_eq_iff_eq_add] using eq
  have around t (ht : 0 ≤ t) i : (fun u => (μ u).mass i) =ᶠ[𝓝 t] fun u => y u i/(m+u) := by
    have ne : ∀ᶠ u in 𝓝 t, ∀ j, μ₀.mass j/2 < y u j := eventually_all.mpr fun j =>
      (dy t j).continuousAt.eventually (lt_mem_nhds (by linarith [bound t ht j,μ₀.positive j]))
    filter_upwards [ne] with u hu
    simpa [μ,tot] using agree (y u) (fun i => (hu i).le) i
  refine ⟨μ,r,x,Pool.ext (funext fun i => by simpa [y0,Pi.smul_apply,smul_eq_mul,show m≠0 by linarith] using (around 0 le_rfl i).eq_of_nhds),
    by simp [r,hw],by simp [x,hw],fun t ht i => ⟨hasDerivAt_pi.mp (dw t).fst.fst i,
      hasDerivAt_pi.mp (dw t).fst.snd i,?_⟩⟩
  have dd := (dy t i).div ((hasDerivAt_id t).const_add m) (by linarith : m+t≠0)
  apply HasDerivAt.congr_of_eventuallyEq _ (around t ht i)
  convert dd using 1
  rw [(around t ht i).eq_of_nhds]
  dsimp; field_simp

/-- From every finite centered initial reward, every logit vector and every
interior initial pool, the finite-speed flow exists and inherits global DPO
attraction to the same equilibrium. -/
theorem finite_history_global_from_start {P : ι → ι → ℝ} (hP : Admissible P) (ρ z μ₀ : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z)
    (attract : ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass))
    (r₀ x₀ : ι → ℝ) (hc₀ : ∑ i,r₀ i=0) :
    (∃ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), μ 0=μ₀ ∧ r 0=r₀ ∧ x 0=x₀ ∧ IsRlhfHistory P ρ τ α μ r x) ∧
    ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), μ 0=μ₀ → r 0=r₀ → x 0=x₀ → IsRlhfHistory P ρ τ α μ r x →
      Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass) ∧ Tendsto r atTop (𝓝 (historyFit hP z)) ∧
      Tendsto x atTop (𝓝 (targetLogits ρ τ (historyFit hP z))) ∧
      Tendsto (fun t => (softmax (x t)).mass) atTop (𝓝 z.mass) :=
  ⟨finite_history_existence P hP ρ μ₀ τ α r₀ x₀,fun μ r x _ hr _ hd =>
    finite_history_global_convergence hP ρ z hτ hα hz attract μ r x hd (by rw [hr]; exact hc₀)⟩


/-- Policy convergence also holds for arbitrary reward representatives. Removing
the initial reward's constant offset leaves the full policy and history curves
unchanged and places the reward in centered coordinates. -/
theorem finite_history_policy_from_any_start {P : ι → ι → ℝ} (hP : Admissible P) (ρ z μ₀ : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hz : IsDpoFixed P ρ τ z z)
    (attract : ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → Tendsto (fun t => (γ t).mass) atTop (𝓝 z.mass))
    (r₀ x₀ : ι → ℝ) :
    (∃ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), μ 0=μ₀ ∧ r 0=r₀ ∧ x 0=x₀ ∧ IsRlhfHistory P ρ τ α μ r x) ∧
    ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), μ 0=μ₀ → r 0=r₀ → x 0=x₀ → IsRlhfHistory P ρ τ α μ r x →
      Tendsto (fun t => (μ t).mass) atTop (𝓝 z.mass) ∧
      Tendsto (fun t => (softmax (x t)).mass) atTop (𝓝 z.mass) := by
  refine ⟨finite_history_existence P hP ρ μ₀ τ α r₀ x₀,fun μ r x _ h₀ _ hd => ?_⟩
  let c := (∑ i,r₀ i)/(Fintype.card ι : ℝ)
  let s := fun t i => r t i-c
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have centered : ∑ i,s 0 i=0 := by
    simp [s,c,h₀,sum_sub_distrib,nsmul_eq_mul]
    field_simp
    ring
  have target t i : targetLogits ρ τ (s t) i=targetLogits ρ τ (r t) i := by
    have eq j : Real.log (ρ.mass j)+(r t j-c)/τ=(Real.log (ρ.mass j)+r t j/τ)-c/τ := by ring
    simp only [targetLogits,center,s,eq,sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul]
    field_simp; ring
  have flow : IsRlhfHistory P ρ τ α μ s x := by
    intro t ht i
    refine ⟨?_,by rw [target]; exact (hd t ht i).2.1,(hd t ht i).2.2⟩
    simpa only [s,rewardGradient,sub_sub_sub_cancel_right] using ((hd t ht i).1).sub_const c
  obtain ⟨mh,_,_,ph⟩ := finite_history_global_convergence hP ρ z hτ hα hz attract μ s x flow centered
  exact ⟨mh,ph⟩

end PreferenceLearning
