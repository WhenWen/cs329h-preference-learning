import PreferenceLearning.RewardDissipation
import PreferenceLearning.RewardFlow

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology
variable {ι : Type*} [Fintype ι]

/-- The sum of BT gradient components in a cut is precisely its outgoing flux. -/
theorem reward_gradient_cut (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι)
    (r : ι → ℝ) (U : Finset ι) [DecidableEq ι] :
    ∑ i ∈ U, rewardGradient P μ r i =
      4 * ∑ i ∈ U, ∑ j ∈ Uᶜ, μ.mass i * μ.mass j * (link (r i-r j)-P i j) := by
  let a := fun i j => μ.mass i * μ.mass j * (link (r i-r j)-P i j)
  have skew i j : a j i = -a i j := by
    dsimp [a]
    rw [show r j-r i = -(r i-r j) by ring, link_neg]
    rw [show P j i = 1-P i j by linarith [hP.reciprocal i j]]
    ring
  have inside : ∑ i ∈ U, ∑ j ∈ U, a i j = 0 := by
    have h : (∑ i ∈ U, ∑ j ∈ U, a i j) = -(∑ i ∈ U, ∑ j ∈ U, a i j) := by
      trans ∑ i ∈ U, ∑ j ∈ U, a j i
      · exact sum_comm
      simp only [← sum_neg_distrib]
      exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => skew i j
    linarith
  have row i : rewardGradient P μ r i = 4 * ∑ j, a i j := by
    simp [rewardGradient,a,mul_assoc,← mul_sum]
  rw [sum_congr rfl (fun i _ => row i),← mul_sum]
  congr 1
  calc _ = (∑ i ∈ U, ∑ j ∈ U, a i j) + ∑ i ∈ U, ∑ j ∈ Uᶜ, a i j := by
             simp only [← sum_add_distrib,sum_add_sum_compl]
       _ = _ := by rw [inside,zero_add]

/-- A bounded-time maximum of a family of scalar observables can exceed its initial
maximum only at a point where an active observable has nonnegative derivative. -/
private theorem finite_max_principle {κ : Type*} [Fintype κ] [Nonempty κ]
    (f f' : κ → ℝ → ℝ) {T M : ℝ} (hT : 0 ≤ T)
    (hd : ∀ i t, t ∈ Icc 0 T → HasDerivAt (f i) (f' i t) t)
    (h₀ : ∀ i, f i 0 ≤ M)
    (inward : ∀ i t, t ∈ Ioc 0 T → M < f i t → (∀ j, f j t ≤ f i t) → f' i t < 0) :
    ∀ i, f i T ≤ M := by
  classical
  have maxAt i := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hT)
    (show ContinuousOn (f i) (Icc 0 T) from fun t ht => (hd i t ht).continuousAt.continuousWithinAt)
  choose s hs hm using maxAt
  obtain ⟨k,_,hk⟩ := exists_max_image univ (fun i => f i (s i)) univ_nonempty
  have upper i t (ht : t ∈ Icc 0 T) : f i t ≤ f k (s k) :=
    (hm i ht).trans (hk _ (mem_univ _))
  intro i
  by_contra! h
  have big := h.trans_le (upper i T ⟨hT,le_rfl⟩)
  have pos : 0 < s k := lt_of_le_of_ne (hs k).1 (fun he => (h₀ k).not_gt (he ▸ big))
  have neg := inward k (s k) ⟨pos,(hs k).2⟩ big (fun j => upper j _ (hs k))
  have sl := ((hasDerivAt_iff_tendsto_slope_left_right.mp (hd k _ (hs k))).1).eventually
    (gt_mem_nhds neg)
  obtain ⟨u,hu,hsl⟩ := (sl.and (Ioo_mem_nhdsLT pos)).exists
  have le := upper k u ⟨hsl.1.le,hsl.2.le.trans (hs k).2⟩
  rw [slope_def_field] at hu
  exact (div_nonneg_of_nonpos (sub_nonpos.mpr le) (sub_nonpos.mpr hsl.2.le)).not_gt hu

private def cutCapacity (n : ℕ) (C k : ℝ) := C*k*(n-k)

/-- Uniform reward confinement for arbitrary, time-varying full-support sampling.
The quadratic cut capacities force every residual across a maximizing cut to point
inward, even when the sampling weights vary rapidly. -/
theorem reward_cut_confinement (P : ι → ι → ℝ) (hP : Admissible P)
    {α C M : ℝ} (hα : 0 < α) (hPcut : ∀ i j, P i j < link (2*C))
    (μ : ℝ → Pool ι) (r : ℝ → ι → ℝ)
    (hd : ∀ t ≥ 0, ∀ i, HasDerivAt (fun u => r u i) (-α*rewardGradient P (μ t) (r t) i) t)
    (init : ∀ U : Finset ι, (∑ i ∈ U,r 0 i) - C*U.card*(Fintype.card ι-U.card : ℝ) ≤ M)
    (hcent : ∀ t ≥ 0, ∑ i,r t i = 0) (hM : 0 ≤ M) :
    ∀ t ≥ 0, ∀ U : Finset ι, (∑ i ∈ U,r t i) - C*U.card*(Fintype.card ι-U.card : ℝ) ≤ M := by
  classical
  let n := Fintype.card ι
  let f := fun (U : Finset ι) t => (∑ i ∈ U,r t i) - cutCapacity n C U.card
  let f' := fun (U : Finset ι) t => -α * ∑ i ∈ U, rewardGradient P (μ t) (r t) i
  intro T hT
  apply finite_max_principle f f' hT _ init
  · intro U t ht big maxim
    have ne : U.Nonempty := by
      by_contra! he
      simp [f,cutCapacity,he] at big
      linarith
    have nec : Uᶜ.Nonempty := by
      by_contra! he
      have eq : U = Finset.univ := by simpa using he
      simp [f,cutCapacity,eq,n,hcent t ht.1.le] at big
      linarith
    have sep (i) (hi : i ∈ U) (j) (hj : j ∈ Uᶜ) : 2*C ≤ r t i-r t j := by
      have hj' := mem_compl.mp hj
      have hl := maxim (U.erase i)
      have hr := maxim (insert j U)
      have hc : (U.erase i).card + 1 = U.card := card_erase_add_one hi
      have hc' : ((U.erase i).card : ℝ)+1=U.card := by exact_mod_cast hc
      have hs := sum_erase_add U (r t) hi
      simp only [f,cutCapacity,card_insert_of_notMem hj',Nat.cast_add,Nat.cast_one,
        sum_insert hj'] at hr hl
      rw [show ((U.erase i).card : ℝ) = U.card-1 by linarith] at hl
      linarith only [hl,hr,hs]
    change -α * _ < 0
    apply mul_neg_of_neg_of_pos (neg_lt_zero.mpr hα)
    rw [reward_gradient_cut P hP]
    exact mul_pos (by norm_num) (sum_pos (fun i hi => sum_pos (fun j hj =>
      mul_pos (mul_pos ((μ t).positive i) ((μ t).positive j))
        (sub_pos.mpr ((hPcut i j).trans_le (link_strictMono.monotone (sep i hi j hj))))) nec) ne)
  · intro U t ht
    simpa only [f,f',← mul_sum] using
      (HasDerivAt.fun_sum (u := U) (fun i _ => hd t ht.1 i)).sub_const (cutCapacity n C U.card)

variable [Nonempty ι]

/-- The three equations in physical time, including the initial unit of history. -/
def IsRlhfHistory (P : ι → ι → ℝ) (ρ : Pool ι) (τ α : ℝ)
    (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ) : Prop :=
  ∀ t ≥ 0, ∀ i,
    HasDerivAt (fun u => r u i) (-α*rewardGradient P (μ t) (r t) i) t ∧
    HasDerivAt (fun u => x u i) (targetLogits ρ τ (r t) i-x t i) t ∧
    HasDerivAt (fun u => (μ u).mass i) (((softmax (x t)).mass i-(μ t).mass i)/(1+t)) t

/-- Every centered reward trajectory has bounded coordinates, independently of
the time-dependent sampling pool. -/
theorem history_reward_bound (P : ι → ι → ℝ) (hP : Admissible P)
    {α : ℝ} (hα : 0 < α) (μ : ℝ → Pool ι) (r : ℝ → ι → ℝ)
    (hd : ∀ t ≥ 0, ∀ i, HasDerivAt (fun u => r u i) (-α*rewardGradient P (μ t) (r t) i) t)
    (h₀ : ∑ i,r 0 i = 0) : ∃ R ≥ 0, ∀ t ≥ 0, ∀ i, |r t i| ≤ R := by
  classical
  have ds t (ht : 0 ≤ t) : HasDerivAt (fun u => ∑ i,r u i) 0 t := by
    simpa only [← mul_sum,reward_gradient_sum P hP,mul_zero] using
      HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hd t ht i)
  have cent t (ht : 0 ≤ t) : ∑ i,r t i=0 := by
    rw [← h₀]
    exact constant_of_has_deriv_right_zero (a := 0) (b := t)
      (fun u hu => (ds u hu.1).continuousAt.continuousWithinAt)
      (fun u hu => (ds u hu.1).hasDerivWithinAt) t ⟨ht,le_rfl⟩
  obtain ⟨k,_,hk⟩ := exists_max_image Finset.univ (fun a : ι × ι => P a.1 a.2) univ_nonempty
  let p := P k.1 k.2
  have hp : 0 < p := hP.pos _ _
  have hp' : 0 < 1-p := sub_pos.mpr (hP.lt_one _ _)
  let z := Real.log (p/(1-p))/4
  have lz : link z = p := by
    unfold link z
    rw [show 4*(Real.log (p/(1-p))/4)=Real.log (p/(1-p)) by ring,Real.exp_neg,
      Real.exp_log (div_pos hp hp')]
    field_simp
    ring
  let C := |z|+1
  have cut i j : P i j < link (2*C) := (hk (i,j) (mem_univ _)).trans_lt (by
    change p < link (2*C)
    rw [← lz]
    exact link_strictMono (by dsimp [C]; linarith [le_abs_self z,abs_nonneg z]))
  let n : ℝ := Fintype.card ι
  let e := fun (U : Finset ι) => (∑ i ∈ U,r 0 i) - C*U.card*(n-U.card)
  obtain ⟨U,_,hU⟩ := exists_max_image Finset.univ e univ_nonempty
  let M := max 0 (e U)
  have bounds := reward_cut_confinement P hP hα cut μ r hd
    (M := M) (fun V => (hU V (mem_univ _)).trans (le_max_right _ _)) cent (le_max_left _ _)
  let B := |M|+|C*(n-1)|
  have bpos : 0 ≤ B := by dsimp [B]; positivity
  have ub t (ht : 0 ≤ t) i : r t i ≤ B := by
    have hh := bounds t ht {i}
    simp only [sum_singleton,Finset.card_singleton,Nat.cast_one,mul_one] at hh
    change r t i-C*(n-1) ≤ M at hh
    dsimp [B]; linarith [le_abs_self M,le_abs_self (C*(n-1))]
  refine ⟨(n+1)*B,by dsimp [n]; positivity,fun t ht i => abs_le.mpr ⟨?_,?_⟩⟩
  · let V := Finset.univ.erase i
    have hh := sum_le_sum (s := V) (fun j _ => ub t ht j)
    have eqn := sum_erase_add Finset.univ (r t) (mem_univ i)
    rw [cent t ht] at eqn
    change (∑ j ∈ V,r t j)+r t i=0 at eqn
    simp only [sum_const,nsmul_eq_mul] at hh
    have card : (V.card : ℝ) ≤ n := by dsimp [n]; exact_mod_cast card_le_univ V
    nlinarith [mul_le_mul_of_nonneg_right card bpos]
  · exact (ub t ht i).trans (by nlinarith [mul_nonneg (show 0 ≤ n by dsimp [n]; positivity) bpos])

end PreferenceLearning
