import PreferenceLearning.FiniteHistory

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The unique centered Bradley–Terry fit used by the DPO comparator. -/
noncomputable def historyFit {P : ι → ι → ℝ} (hP : Admissible P) (μ : Pool ι) : ι → ℝ :=
  (weighted_ranking P hP μ).exists.choose

private theorem fit_spec {P : ι → ι → ℝ} (hP : Admissible P) (μ : Pool ι) :
    (∑ i,historyFit hP μ i)=0 ∧ IsFit P μ (historyFit hP μ) :=
  ⟨(weighted_ranking P hP μ).exists.choose_spec.1,(weighted_ranking P hP μ).exists.choose_spec.2.2.1⟩

private theorem centered_le_of_osc {v : ι → ℝ} (hc : ∑ j,v j=0) {D : ℝ}
    (h : ∀ i j, |v i-v j| ≤ D) (i : ι) : |v i| ≤ D := by
  let n : ℝ := Fintype.card ι
  have hn : 0 < n := by dsimp [n]; positivity
  have h1 : |∑ j, (v i-v j)| ≤ ∑ _j : ι,D :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => h i j)
  simp only [sum_sub_distrib,hc,sum_const,card_univ,nsmul_eq_mul,sub_zero,abs_mul,
    abs_of_nonneg (show 0 ≤ (Fintype.card ι : ℝ) by positivity)] at h1
  exact le_of_mul_le_mul_left h1 hn

/-- The speed of the fitted reward along the physical-time history is bounded by
a constant times the inverse history mass. The constant depends only on the
preference matrix and the number of actions. -/
theorem history_fit_speed {P : ι → ι → ℝ} (hP : Admissible P) (M : ℝ := 1)
    (hM : 1 ≤ M := by norm_num) :
    ∃ B ≥ 0, ∀ (μ p : ℝ → Pool ι),
      (∀ t ≥ 0, ∀ i, HasDerivAt (fun u => (μ u).mass i)
        (((p t).mass i-(μ t).mass i)/(M+t)) t) →
      ∀ t ≥ 0, ∃ v : ι → ℝ, HasDerivAt (fun u => historyFit hP (μ u)) v t ∧
        ∀ i, |v i| ≤ B/(1+t) := by
  classical
  obtain ⟨R,hR,range⟩ := uniform_fit_range P hP
  have cont : Continuous linkSlope := by unfold linkSlope link; fun_prop (disch := intros; positivity)
  obtain ⟨a,_,amin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr (show -R ≤ R by linarith))
    cont.continuousOn
  let m := linkSlope a
  have hm : 0 < m := linkSlope_pos _
  let n : ℝ := Fintype.card ι
  refine ⟨2/m*n,by dsimp [n]; positivity,fun μ p hd t ht => ?_⟩
  let s := historyFit hP (μ t)
  let z := fun i => ((p t).mass i-(μ t).mass i)/(M+t)
  have dm : HasDerivAt (fun u => (μ u).mass) z t := hasDerivAt_pi.mpr (hd t ht)
  obtain ⟨g,hg,_,he,hbound⟩ := fit_derivative_oscillation hP (μ t) s
    (fit_spec hP _).2 (fit_spec hP _).1
  let v := fderiv ℝ g (μ t).mass z
  have ds : HasDerivAt (fun u => historyFit hP (μ u)) v t := by
    apply ((hg.differentiableAt (by simp)).hasFDerivAt.comp_hasDerivAt t dm).congr_of_eventuallyEq
    filter_upwards [dm.continuousAt.tendsto.eventually he] with u hu
    exact centered_fit_unique (fit_spec hP _).2 (hu.2 _ rfl) (fit_spec hP _).1 hu.1
  refine ⟨v,ds,?_⟩
  have sumzero : ∑ j,v j=0 := by
    have dd := HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => hasDerivAt_pi.mp ds j)
    exact dd.unique ((hasDerivAt_const t (0:ℝ)).congr_of_eventuallyEq
      (.of_forall fun u => (fit_spec hP (μ u)).1))
  have err i j : |link (s i-s j)-P i j| ≤ 1 := by
    have lo : 0 < link (s i-s j) := by unfold link; positivity
    have hi : link (s i-s j) < 1 := by
      unfold link
      apply (inv_lt_one₀ (by positivity)).mpr
      linarith [Real.exp_pos (-(4*(s i-s j)))]
    exact abs_le.mpr ⟨by linarith [hP.lt_one i j],by linarith [hP.pos i j]⟩
  have slope i j : m ≤ linkSlope (s i-s j) := amin ⟨by linarith [range _ s (fit_spec hP _).2 j i],
    range _ s (fit_spec hP _).2 i j⟩
  have mass (q : Pool ι) i : q.mass i ≤ 1 := q.total ▸ single_le_sum
    (fun j _ => (q.positive j).le) (mem_univ i)
  have htime : 0 < M+t := by linarith
  have sz : (∑ i,|z i|) ≤ n/(M+t) := calc
    _ ≤ ∑ _i : ι,1/(M+t) := sum_le_sum fun i _ => by
      rw [show |z i| = |(p t).mass i-(μ t).mass i|/(M+t) by simp [z,abs_div,abs_of_pos htime]]
      apply div_le_div_of_nonneg_right _ htime.le
      exact abs_le.mpr ⟨by linarith [mass (μ t) i,(p t).positive i],by linarith [mass (p t) i,(μ t).positive i]⟩
    _ = _ := by simp [n,nsmul_eq_mul,div_eq_mul_inv]
  apply centered_le_of_osc sumzero
  intro i j
  calc _ ≤ 2*1/m*∑ i,|z i| := hbound z 1 m hm err slope i j
       _ ≤ 2*1/m*(n/(M+t)) := by gcongr
       _ ≤ 2*1/m*(n/(1+t)) := by gcongr
       _ = _ := by ring


/-- A stable scalar energy driven by inverse-square forcing decays at the same
rate. A shifted time scale gives a strict supersolution even at time zero. -/
private theorem inverse_square_comparison {k A N : ℝ} (hk : 0 < k) (hA : 0 ≤ A) (hN : 0 ≤ N) :
    ∃ M ≥ 0, ∀ (E E' : ℝ → ℝ), E 0 ≤ N → (∀ t ≥ 0, 0 ≤ E t) →
      (∀ t ≥ 0, HasDerivAt E (E' t) t) →
      (∀ t ≥ 0, E' t ≤ -k*E t+A/(1+t)^2) → ∀ t ≥ 0, (1+t)^2*E t ≤ M := by
  let a := 1+4/k
  have ha : 1 ≤ a := by dsimp [a]; linarith [div_pos (by norm_num : (0:ℝ)<4) hk]
  let M := max (a^2*N) (2*(a^2*A+1)/k)
  have Mlo : 2*(a^2*A+1) ≤ M*k := (div_le_iff₀ hk).mp (le_max_right _ _)
  have Mpos : 0 ≤ M := (mul_nonneg (sq_nonneg _) hN).trans (le_max_left _ _)
  refine ⟨M,Mpos,fun E E' init pos hd loss t ht => ?_⟩
  let H := fun t => (a+t)^2*E t
  have der t (ht : 0 ≤ t) := (((hasDerivAt_id t).const_add a).pow 2).mul (hd t ht)
  have bd : H t ≤ M := by
    apply image_le_of_deriv_right_lt_deriv_boundary (f := H) (B := fun _ => M)
      (B' := fun _ => 0) (a := 0) (b := t)
      (fun u hu => (der u hu.1).continuousAt.continuousWithinAt)
      (fun u hu => (der u hu.1).hasDerivWithinAt) _ (fun u => hasDerivAt_const u M) _ ⟨ht,le_rfl⟩
    · change (a+0)^2*E 0 ≤ M
      rw [add_zero]
      exact (mul_le_mul_of_nonneg_left init (sq_nonneg a)).trans (le_max_left _ _)
    · intro u hu he
      change (a+u)^2*E u=M at he
      have ht1 : 0 < 1+u := by linarith [hu.1]
      have hu1 : 0 < a+u := by linarith [hu.1]
      have hratio : (a+u)^2*(A/(1+u)^2) ≤ a^2*A := by
        rw [← mul_div_assoc,div_le_iff₀ (sq_pos_of_pos ht1)]
        have h : a+u ≤ a*(1+u) := by nlinarith [mul_le_mul_of_nonneg_right ha hu.1]
        have hh := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hu1.le h 2) hA
        nlinarith only [hh]
      have l := mul_le_mul_of_nonneg_left (loss u hu.1) (sq_nonneg (a+u))
      have ak : 4 ≤ k*(a+u) := by
        have ha' : k*a=k+4 := by dsimp [a]; field_simp
        nlinarith [mul_nonneg hk.le hu.1]
      have d := mul_le_mul_of_nonneg_right ak (mul_nonneg hu1.le (pos u hu.1))
      change (2:ℕ)*(a+u)^(2-1 : ℕ)*1*E u+(a+u)^2*E' u < 0
      norm_num
      nlinarith only [l,hratio,d,Mlo,show k*((a+u)^2*E u)=k*M by rw [he]]
  exact (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by linarith) (by linarith : 1+t ≤ a+t) 2)
    (pos t ht)).trans bd

private theorem squared_tracking {k A N : ℝ} (hk : 0 < k) (_hN : 0 ≤ N) :
    ∃ B ≥ 0, ∀ (d d' : ℝ → ι → ℝ), (∀ i, |d 0 i| ≤ N) →
      (∀ t ≥ 0, ∀ i, HasDerivAt (fun u => d u i) (d' t i) t) →
      (∀ t ≥ 0, (∑ i,d t i*d' t i) ≤ -k*(∑ i,(d t i)^2) + ∑ i, |d t i| *(A/(1+t))) →
      ∀ t ≥ 0, ∀ i, |d t i| ≤ B/(1+t) := by
  let n : ℝ := Fintype.card ι
  let F := n*A^2/k
  obtain ⟨M,hM,bound⟩ := inverse_square_comparison hk (show 0 ≤ F by dsimp [F,n]; positivity)
    (show 0 ≤ n*N^2 by dsimp [n]; positivity)
  refine ⟨Real.sqrt M,Real.sqrt_nonneg _,fun d d' init dd diss => ?_⟩
  let E := fun t => ∑ i,(d t i)^2
  let E' := fun t => 2*∑ i,d t i*d' t i
  have der t (ht : 0 ≤ t) : HasDerivAt E (E' t) t := by
    convert HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => (dd t ht i).pow 2) using 1
    simp only [E',mul_sum]; apply sum_congr rfl; intro i _; ring
  have loss t (ht : 0 ≤ t) : E' t ≤ -k*E t+F/(1+t)^2 := by
    have htime : 0 < 1+t := by linarith
    have young (i) : 2*(|d t i| *(A/(1+t))) ≤ k*(d t i)^2+(A/(1+t))^2/k := by
      rw [add_comm (k*_),← sub_le_iff_le_add,le_div_iff₀ hk]
      nlinarith only [sq_nonneg (k*|d t i|-A/(1+t)),sq_abs (d t i),
        show (k*|d t i|)^2=k^2*(d t i)^2 by rw [mul_pow,sq_abs]]
    have sy := sum_le_sum (s := Finset.univ) (fun i _ => young i)
    simp only [← mul_sum,sum_add_distrib,sum_const,card_univ,nsmul_eq_mul] at sy
    have eqn : n*((A/(1+t))^2/k)=F/(1+t)^2 := by dsimp [F]; rw [div_pow]; ring
    dsimp only [E',E]
    nlinarith only [sy,diss t ht,eqn]
  have ini : E 0 ≤ n*N^2 := calc
    _ ≤ ∑ _i : ι,N^2 := sum_le_sum fun i _ => by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (init i) 2
    _ = _ := by simp [n,nsmul_eq_mul]
  have bound := bound E E' ini (fun _ _ => sum_nonneg fun i _ => sq_nonneg _) der loss
  intro t ht i
  have htime : 0 < 1+t := by linarith
  apply (le_div_iff₀ htime).mpr
  have single : (d t i)^2 ≤ E t := single_le_sum (s := Finset.univ) (fun j _ => sq_nonneg _) (mem_univ _)
  have sq : (|d t i| *(1+t))^2 ≤ (Real.sqrt M)^2 := by
    rw [mul_pow,sq_abs,Real.sq_sqrt hM,mul_comm]
    exact (mul_le_mul_of_nonneg_left single (sq_nonneg _)).trans (bound t ht)
  nlinarith [Real.sqrt_nonneg M]

omit [Nonempty ι] in
private theorem target_centered (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) (hs : ∑ i,s i=0) (i : ι) :
    targetLogits ρ τ s i = center (fun j => Real.log (ρ.mass j)) i + s i/τ := by
  simp [targetLogits,center,sum_add_distrib,← sum_div,hs]; ring

/-- In physical time the reward, logit, and policy all track their moving DPO
values at inverse-history-mass rate, for every positive reward update speed. -/
theorem finite_history_tracking_uniform {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ : Pool ι) {τ α N b₀ : ℝ} (hτ : 0 < τ) (hα : 0 < α) (hN : 0 ≤ N) (hb₀ : 0 < b₀)
    (m : ℝ := 1) (hm : 1 ≤ m := by norm_num) :
    ∃ C ≥ 0, ∀ (μ : ℝ → Pool ι) (r x : ℝ → ι → ℝ), IsRlhfHistory P ρ τ α μ r x m →
      (∑ i,r 0 i)=0 → ‖r 0‖ ≤ N → ‖x 0‖ ≤ N → (∀ i,b₀ ≤ (μ 0).mass i) → ∀ t ≥ 0,
      ‖r t-historyFit hP (μ t)‖ ≤ C/(1+t) ∧ ‖x t-targetLogits ρ τ (historyFit hP (μ t))‖ ≤ C/(1+t) ∧
      ‖(softmax (x t)).mass-(dpoResponse P hP ρ τ (μ t)).mass‖ ≤ C/(1+t) := by
  classical
  obtain ⟨R,X,b,hR,hX,hb,unif⟩ := finite_history_confinement_uniform P hP ρ (τ := τ) hα hN hb₀ m hm
  obtain ⟨A,hA,speed⟩ := history_fit_speed hP m hm
  obtain ⟨D,hD,range⟩ := uniform_fit_range P hP
  obtain ⟨k,hk,coercive⟩ := reward_coercive_uniform P (R := D+2*R) (by positivity) hb
  have fitBound (q : Pool ι) (i : ι) : |historyFit hP q i| ≤ D :=
    centered_le_of_osc (fit_spec hP q).1 (fun j l => abs_le.mpr
      ⟨by linarith [range q _ (fit_spec hP q).2 l j],range q _ (fit_spec hP q).2 j l⟩) i
  let Z := ‖center (fun j => Real.log (ρ.mass j))‖+D/τ
  have hZ : 0 ≤ Z := by dsimp [Z]; positivity
  have targetBound (q : Pool ι) (i : ι) : |targetLogits ρ τ (historyFit hP q) i| ≤ Z := by
    rw [target_centered _ _ _ (fit_spec hP q).1]
    apply (abs_add_le ..).trans
    rw [abs_div,abs_of_pos hτ]
    exact add_le_add (norm_le_pi_norm (center (fun j => Real.log (ρ.mass j))) i) (div_le_div_of_nonneg_right (fitBound q i) hτ.le)
  obtain ⟨B,hB,reward⟩ := squared_tracking (ι := ι) (A := A) (mul_pos hα hk) (add_nonneg hN hD)
  obtain ⟨L,hL,logit⟩ := squared_tracking (ι := ι) (k := 1) (A := (B+A)/τ) (by norm_num) (add_nonneg hN hZ)
  let sm := fun w : ι → ℝ => (softmax w).mass
  have smooth : ContDiff ℝ 1 sm := by unfold sm softmax; fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  obtain ⟨K,hK⟩ := smooth.contDiffOn.exists_lipschitzOnWith
    (s := Metric.closedBall 0 (X+L)) (by norm_num) (convex_closedBall _ _) (isCompact_closedBall _ _)
  let C := B+L+(K:ℝ)*L
  refine ⟨C,by dsimp [C]; positivity,fun μ r x traj hc₀ rinit xinit floor0 => ?_⟩
  let s := fun t => historyFit hP (μ t)
  let v := deriv s
  have box := unif μ r x traj hc₀ rinit xinit floor0
  have vel t (ht : 0 ≤ t) : HasDerivAt s (v t) t ∧ ∀ i,|v t i| ≤ A/(1+t) := by
    obtain ⟨w,hw,bd⟩ := speed μ (fun u => softmax (x u)) (fun u hu i => (traj u hu i).2.2) t ht
    have eq : v t=w := hw.deriv
    exact eq ▸ ⟨hw,bd⟩
  have sumder t (ht : 0 ≤ t) : HasDerivAt (fun u => ∑ i,r u i) 0 t := by
    simpa only [← mul_sum,reward_gradient_sum P hP,mul_zero] using
      HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => (traj t ht i).1)
  have cent t (ht : 0 ≤ t) : ∑ i,r t i=0 := by
    rw [← hc₀]
    exact constant_of_has_deriv_right_zero (a := 0) (b := t)
      (fun u hu => (sumder u hu.1).continuousAt.continuousWithinAt)
      (fun u hu => (sumder u hu.1).hasDerivWithinAt) t ⟨ht,le_rfl⟩
  let d := fun t => r t-s t
  let g := fun t => rewardGradient P (μ t) (r t)
  let d' := fun t i => -α*g t i-v t i
  have dd t (ht : 0 ≤ t) i : HasDerivAt (fun u => d u i) (d' t i) t :=
    ((traj t ht i).1).sub (hasDerivAt_pi.mp (vel t ht).1 i)
  have curv t (ht : 0 ≤ t) : k*(∑ i,(d t i)^2) ≤ ∑ i,d t i*g t i := by
    apply coercive (s t) _ (μ t) (r t) (fit_spec hP _).2 (fun i => ((box t ht).2.2 i).2)
    · intro i j
      have bd (l : ι) : |r t l| ≤ R := (norm_le_pi_norm (r t) l).trans (box t ht).1
      exact (abs_sub ..).trans (by linarith [bd i,bd j])
    · simp only [sum_sub_distrib,cent t ht,show ∑ i,s t i=0 from (fit_spec hP _).1,sub_self]
    · intro i j
      exact abs_le.mpr ⟨by linarith [range _ (s t) (fit_spec hP _).2 j i],
        by linarith [range _ (s t) (fit_spec hP _).2 i j]⟩
  have rb := reward d d' (fun i => (abs_sub ..).trans
    (add_le_add ((norm_le_pi_norm _ i).trans rinit) (fitBound _ i))) dd (by
    intro t ht
    have split i : d t i*d' t i = -α*(d t i*g t i) + -(d t i*v t i) := by dsimp [d']; ring
    simp only [split,sum_add_distrib,← mul_sum]
    apply add_le_add
    · nlinarith only [mul_le_mul_of_nonneg_left (curv t ht) hα.le]
    · apply sum_le_sum
      intro i _
      calc _ ≤ |d t i*v t i| := neg_le_abs _
           _ ≤ _ := by rw [abs_mul]; gcongr; exact (vel t ht).2 i)
  let y := fun t => x t-targetLogits ρ τ (s t)
  let f := fun t i => d t i/τ-v t i/τ
  let y' := fun t i => -y t i+f t i
  have dy t (ht : 0 ≤ t) i : HasDerivAt (fun u => y u i) (y' t i) t := by
    have target u := target_centered ρ τ (s u) (fit_spec hP _).1 i
    have dt := ((hasDerivAt_pi.mp (vel t ht).1 i).div_const τ).const_add (center (fun j => Real.log (ρ.mass j)) i)
    have dt' : HasDerivAt (fun u => targetLogits ρ τ (s u) i) (v t i/τ) t :=
      dt.congr_of_eventuallyEq (.of_forall target)
    convert ((traj t ht i).2.1).sub dt' using 1
    dsimp [y',y,f,d]
    rw [target,target_centered ρ τ (r t) (cent t ht)]
    ring
  have force t (ht : 0 ≤ t) i : |f t i| ≤ ((B+A)/τ)/(1+t) := calc
    _ ≤ |d t i/τ| + |v t i/τ| := abs_sub ..
    _ ≤ B/(1+t)/τ+A/(1+t)/τ := by rw [abs_div,abs_div,abs_of_pos hτ]; gcongr <;> first | exact rb t ht i | exact (vel t ht).2 i
    _ = _ := by ring
  have lb := logit y y' (fun i => (abs_sub ..).trans
    (add_le_add ((norm_le_pi_norm _ i).trans xinit) (targetBound _ i))) dy (by
      intro t ht
      rw [mul_sum,← sum_add_distrib]
      apply sum_le_sum
      intro i _
      have h := (le_abs_self (y t i*f t i)).trans
        (show |y t i*f t i| ≤ |y t i| * (((B+A)/τ)/(1+t)) by rw [abs_mul]; gcongr; exact force t ht i)
      dsimp [y']; nlinarith)
  intro t ht
  have time : 0 < 1+t := by linarith
  have yn : ‖y t‖ ≤ L/(1+t) := (pi_norm_le_iff_of_nonneg (by positivity)).mpr (lb t ht)
  have dn : ‖d t‖ ≤ B/(1+t) := (pi_norm_le_iff_of_nonneg (by positivity)).mpr (rb t ht)
  have xl : x t ∈ Metric.closedBall 0 (X+L) := by simpa using (show ‖x t‖ ≤ X+L by linarith [(box t ht).2.1])
  have yl : targetLogits ρ τ (s t) ∈ Metric.closedBall 0 (X+L) := by
    have h : ‖x t-targetLogits ρ τ (s t)‖ ≤ L := yn.trans ((div_le_iff₀ time).mpr (by nlinarith [mul_nonneg hL ht]))
    have := norm_sub_le (x t) (x t-targetLogits ρ τ (s t))
    rw [sub_sub_cancel] at this
    simpa using (show ‖targetLogits ρ τ (s t)‖ ≤ X+L by linarith [(box t ht).2.1])
  have agree : (dpoResponse P hP ρ τ (μ t)).mass = sm (targetLogits ρ τ (s t)) := by
    rw [dpo_response_eq_fit hP ρ _ τ (fit_spec hP _).2]
    simp [sm,targetLogits,softmax_center,response,s]
  have pb := hK.dist_le_mul (x := x t) (y := targetLogits ρ τ (s t)) xl yl
  rw [dist_eq_norm,dist_eq_norm] at pb
  have nonneg := mul_nonneg K.coe_nonneg hL
  refine ⟨dn.trans (div_le_div_of_nonneg_right (by dsimp [C]; linarith) time.le),
    yn.trans (div_le_div_of_nonneg_right (by dsimp [C]; linarith) time.le),?_⟩
  rw [agree]
  calc _ ≤ (K:ℝ)*‖y t‖ := pb
       _ ≤ (K:ℝ)*(L/(1+t)) := by gcongr
       _ ≤ C/(1+t) := by rw [← mul_div_assoc]; apply div_le_div_of_nonneg_right _ time.le; dsimp [C]; linarith

/-- Inverse-time tracking specialized to one initial condition. -/
theorem finite_history_tracking_with_mass {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ : Pool ι) {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (μ : ℝ → Pool ι)
    (r x : ℝ → ι → ℝ) (m : ℝ := 1) (hm : 1 ≤ m := by norm_num) (traj : IsRlhfHistory P ρ τ α μ r x m) (hc₀ : ∑ i,r 0 i = 0) :
    ∃ C ≥ 0, ∀ t ≥ 0,
      ‖r t-historyFit hP (μ t)‖ ≤ C/(1+t) ∧
      ‖x t-targetLogits ρ τ (historyFit hP (μ t))‖ ≤ C/(1+t) ∧
      ‖(softmax (x t)).mass-(dpoResponse P hP ρ τ (μ t)).mass‖ ≤ C/(1+t) := by
  classical
  obtain ⟨i,_,hi⟩ := exists_min_image Finset.univ (μ 0).mass univ_nonempty
  obtain ⟨C,hC,bd⟩ := finite_history_tracking_uniform hP ρ hτ hα
    (show 0 ≤ max ‖r 0‖ ‖x 0‖ from (norm_nonneg _).trans (le_max_left _ _)) ((μ 0).positive i) m hm
  exact ⟨C,hC,bd μ r x traj hc₀ (le_max_left _ _) (le_max_right _ _) (fun j => hi j (mem_univ _))⟩

theorem finite_history_tracking {P : ι → ι → ℝ} (hP : Admissible P)
    (ρ : Pool ι) {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) (μ : ℝ → Pool ι)
    (r x : ℝ → ι → ℝ) (traj : IsRlhfHistory P ρ τ α μ r x) (hc₀ : ∑ i,r 0 i = 0) :
    ∃ C ≥ 0, ∀ t ≥ 0,
      ‖r t-historyFit hP (μ t)‖ ≤ C/(1+t) ∧
      ‖x t-targetLogits ρ τ (historyFit hP (μ t))‖ ≤ C/(1+t) ∧
      ‖(softmax (x t)).mass-(dpoResponse P hP ρ τ (μ t)).mass‖ ≤ C/(1+t) := by
  exact finite_history_tracking_with_mass hP ρ hτ hα μ r x 1 le_rfl traj hc₀

end PreferenceLearning
