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

/-- The three equations in elapsed physical time. The default initial mass is one.
At a fixed starting clock t₀ the retained history has mass 1+t₀. -/
def IsRlhfHistory (P : ι → ι → ℝ) (ρ : Pool ι) (τ α : ℝ)
    (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ) (initialMass : ℝ := 1) : Prop :=
  ∀ t ≥ 0, ∀ i,
    HasDerivAt (fun u => r u i) (-α*rewardGradient P (μ t) (r t) i) t ∧
    HasDerivAt (fun u => x u i) (targetLogits ρ τ (r t) i-x t i) t ∧
    HasDerivAt (fun u => (μ u).mass i) (((softmax (x t)).mass i-(μ t).mass i)/(initialMass+t)) t

/-- Every centered reward trajectory has bounded coordinates, independently of
the time-dependent sampling pool. -/
theorem history_reward_bound_uniform (P : ι → ι → ℝ) (hP : Admissible P)
    {α : ℝ} (hα : 0 < α) {N : ℝ} (hN : 0 ≤ N) : ∃ R ≥ 0,
    ∀ (μ : ℝ → Pool ι) (r : ℝ → ι → ℝ),
      (∀ t ≥ 0, ∀ i, HasDerivAt (fun u => r u i) (-α*rewardGradient P (μ t) (r t) i) t) →
      (∑ i,r 0 i)=0 → ‖r 0‖ ≤ N → ∀ t ≥ 0, ∀ i, |r t i| ≤ R := by
  classical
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
  let M := n*N
  let B := |M|+|C*(n-1)|
  have bpos : 0 ≤ B := by dsimp [B]; positivity
  refine ⟨(n+1)*B,by dsimp [n]; positivity,fun μ r hd h₀ init => ?_⟩
  have ds t (ht : 0 ≤ t) : HasDerivAt (fun u => ∑ i,r u i) 0 t := by
    simpa only [← mul_sum,reward_gradient_sum P hP,mul_zero] using
      HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hd t ht i)
  have cent t (ht : 0 ≤ t) : ∑ i,r t i=0 := by
    rw [← h₀]
    exact constant_of_has_deriv_right_zero (a := 0) (b := t)
      (fun u hu => (ds u hu.1).continuousAt.continuousWithinAt)
      (fun u hu => (ds u hu.1).hasDerivWithinAt) t ⟨ht,le_rfl⟩
  have ini (V : Finset ι) : (∑ i ∈ V,r 0 i)-C*V.card*(n-V.card) ≤ M := by
    have hc : (V.card : ℝ) ≤ n := by dsimp [n]; exact_mod_cast card_le_univ V
    have sum := sum_le_sum (s := V) (fun i _ => (le_abs_self (r 0 i)).trans ((norm_le_pi_norm _ i).trans init))
    simp only [sum_const,nsmul_eq_mul] at sum
    dsimp only [M]
    nlinarith only [sum,mul_le_mul_of_nonneg_right hc hN,mul_nonneg
      (show 0 ≤ C*V.card by dsimp [C]; positivity) (sub_nonneg.mpr hc)]
  have bounds := reward_cut_confinement P hP hα cut μ r hd ini cent (show 0 ≤ M by dsimp [M,n]; positivity)
  have ub t (ht : 0 ≤ t) i : r t i ≤ B := by
    have hh := bounds t ht {i}
    simp only [sum_singleton,Finset.card_singleton,Nat.cast_one,mul_one] at hh
    change r t i-C*(n-1) ≤ M at hh
    dsimp [B]; linarith [le_abs_self M,le_abs_self (C*(n-1))]
  intro t ht i
  apply abs_le.mpr ⟨?_,?_⟩
  · let V := Finset.univ.erase i
    have hh := sum_le_sum (s := V) (fun j _ => ub t ht j)
    have eqn := sum_erase_add Finset.univ (r t) (mem_univ i)
    rw [cent t ht] at eqn
    change (∑ j ∈ V,r t j)+r t i=0 at eqn
    simp only [sum_const,nsmul_eq_mul] at hh
    have card : (V.card : ℝ) ≤ n := by dsimp [n]; exact_mod_cast card_le_univ V
    nlinarith [mul_le_mul_of_nonneg_right card bpos]
  · exact (ub t ht i).trans (by nlinarith [mul_nonneg (show 0 ≤ n by dsimp [n]; positivity) bpos])


/-- Uniform reward confinement specialized to one initial reward. -/
theorem history_reward_bound (P : ι → ι → ℝ) (hP : Admissible P)
    {α : ℝ} (hα : 0 < α) (μ : ℝ → Pool ι) (r : ℝ → ι → ℝ)
    (hd : ∀ t ≥ 0, ∀ i, HasDerivAt (fun u => r u i) (-α*rewardGradient P (μ t) (r t) i) t)
    (h₀ : ∑ i,r 0 i = 0) : ∃ R ≥ 0, ∀ t ≥ 0, ∀ i, |r t i| ≤ R := by
  obtain ⟨R,hR,bd⟩ := history_reward_bound_uniform P hP hα (norm_nonneg (r 0))
  exact ⟨R,hR,bd μ r hd h₀ le_rfl⟩

/-- On every physical-time trajectory the logits stay in a ball and both the
current policy and its arithmetic history stay uniformly in the simplex interior. -/
theorem finite_history_confinement_uniform (P : ι → ι → ℝ) (hP : Admissible P)
    (ρ : Pool ι) {τ α N b₀ : ℝ} (hα : 0 < α) (hN : 0 ≤ N) (hb₀ : 0 < b₀)
    (m : ℝ := 1) (hm : 1 ≤ m := by norm_num) :
    ∃ R X b : ℝ, 0 ≤ R ∧ 0 ≤ X ∧ 0 < b ∧
      ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), IsRlhfHistory P ρ τ α μ r x m →
        (∑ i,r 0 i)=0 → ‖r 0‖ ≤ N → ‖x 0‖ ≤ N → (∀ i,b₀ ≤ (μ 0).mass i) →
        ∀ t ≥ 0, ‖r t‖ ≤ R ∧ ‖x t‖ ≤ X ∧ ∀ i,b ≤ (softmax (x t)).mass i ∧ b ≤ (μ t).mass i := by
  classical
  obtain ⟨R,hR,rbd⟩ := history_reward_bound_uniform P hP hα hN
  have tgt : Continuous (targetLogits ρ τ) := by unfold targetLogits center; fun_prop
  obtain ⟨u,_,umax⟩ := (isCompact_closedBall (0 : ι → ℝ) R).exists_isMaxOn
    ⟨0,Metric.mem_closedBall_self hR⟩ tgt.norm.continuousOn
  let X := N+‖targetLogits ρ τ u‖+1
  have hX : 0 < X := by dsimp [X]; positivity
  have cont i : Continuous (fun w : ι → ℝ => (softmax w).mass i) := by
    unfold softmax; fun_prop (disch := intro y; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  choose z hz zm using (fun i => (isCompact_closedBall (0 : ι → ℝ) X).exists_isMinOn
    ⟨0,Metric.mem_closedBall_self hX.le⟩ (cont i).continuousOn)
  let floor := fun i => min ((softmax (z i)).mass i) b₀
  obtain ⟨k,_,hk⟩ := exists_min_image Finset.univ floor univ_nonempty
  let b := floor k
  have hb : 0 < b := lt_min ((softmax _).positive _) hb₀
  refine ⟨R,X,b,hR,hX.le,hb,fun μ r x traj hc₀ rinit xinit floor0 => ?_⟩
  have rn t (ht : 0 ≤ t) : ‖r t‖ ≤ R := (pi_norm_le_iff_of_nonneg hR).mpr
    (rbd μ r (fun u hu i => (traj u hu i).1) hc₀ rinit t ht)
  have xn (t) (ht : 0 ≤ t) : ‖x t‖ ≤ X := by
    apply (pi_norm_le_iff_of_nonneg hX.le).mpr
    intro i
    have side (a : ℝ) (ha : |a|=1) : a*x t i ≤ X := by
      have ds s hs := ((traj s hs i).2.1).const_mul a
      apply image_le_of_deriv_right_lt_deriv_boundary (f := fun s => a*x s i)
        (B := fun _ => X) (B' := fun _ => 0) (a := 0) (b := t)
        (fun s hs => (ds s hs.1).continuousAt.continuousWithinAt)
        (fun s hs => (ds s hs.1).hasDerivWithinAt) _ (fun s => hasDerivAt_const s X) _ ⟨ht,le_rfl⟩
      · apply (le_abs_self _).trans
        rw [abs_mul,ha,one_mul]
        exact (norm_le_pi_norm (x 0) i).trans (by dsimp [X]; linarith [norm_nonneg (targetLogits ρ τ u)])
      · intro s hs he
        have h := umax (show r s ∈ Metric.closedBall 0 R by simpa using rn s hs.1)
        have h' : a*targetLogits ρ τ (r s) i ≤ ‖targetLogits ρ τ u‖ :=
          (le_abs_self _).trans (by rw [abs_mul,ha,one_mul]; exact (norm_le_pi_norm _ i).trans h)
        change a*x s i = X at he
        rw [mul_sub,he]
        dsimp [X]; linarith [norm_nonneg (x 0)]
    exact abs_le.mpr ⟨by linarith [side (-1) (by norm_num)],by simpa using side 1 (by norm_num)⟩
  have pol t (ht : 0 ≤ t) i : b ≤ (softmax (x t)).mass i :=
    ((hk i (mem_univ _)).trans (min_le_left _ _)).trans (zm i (by simpa using xn t ht))
  intro t ht
  refine ⟨rn t ht,xn t ht,fun i => ⟨pol t ht i,?_⟩⟩
  let g := fun s : ℝ => (m+s)*((μ s).mass i-b)
  have dg s (hs : 0 ≤ s) : HasDerivAt g ((softmax (x s)).mass i-b) s := by
    convert ((hasDerivAt_id s).const_add m).mul (((traj s hs i).2.2).sub_const b) using 1
    change _ = 1 * ((μ s).mass i - b) + (m+s)*_
    field_simp [show m+s ≠ 0 by linarith]
    ring
  have mon : MonotoneOn g (Ici 0) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0)
    (fun s hs => (dg s hs).continuousAt.continuousWithinAt)
    (fun s hs => (dg s (interior_subset hs)).hasDerivWithinAt)
    (fun s hs => sub_nonneg.mpr (pol s (interior_subset hs) i))
  have init : b ≤ (μ 0).mass i := ((hk i (mem_univ _)).trans (min_le_right _ _)).trans (floor0 i)
  have val := mon self_mem_Ici ht ht
  dsimp [g] at val
  by_contra! hh
  have hn := mul_neg_of_pos_of_neg (show 0 < m+t by linarith) (sub_neg.mpr hh)
  linarith [mul_nonneg (show 0 ≤ m by linarith) (sub_nonneg.mpr init)]

/-- Confinement for a single full-support initial pool. -/
theorem finite_history_confinement (P : ι → ι → ℝ) (hP : Admissible P)
    (ρ : Pool ι) {τ α : ℝ} (hα : 0 < α) (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ)
    (traj : IsRlhfHistory P ρ τ α μ r x) (h₀ : ∑ i,r 0 i = 0) :
    ∃ R X b : ℝ, 0 ≤ R ∧ 0 ≤ X ∧ 0 < b ∧ ∀ t ≥ 0,
      ‖r t‖ ≤ R ∧ ‖x t‖ ≤ X ∧ ∀ i,b ≤ (softmax (x t)).mass i ∧ b ≤ (μ t).mass i := by
  classical
  obtain ⟨i,_,hi⟩ := exists_min_image Finset.univ (μ 0).mass univ_nonempty
  obtain ⟨R,X,b,hR,hX,hb,box⟩ := finite_history_confinement_uniform P hP ρ (τ := τ) hα
    (show 0 ≤ max ‖r 0‖ ‖x 0‖ from (norm_nonneg _).trans (le_max_left _ _)) ((μ 0).positive i)
  exact ⟨R,X,b,hR,hX,hb,box μ r x traj h₀ (le_max_left _ _) (le_max_right _ _) (fun j => hi j (mem_univ _))⟩

end PreferenceLearning
