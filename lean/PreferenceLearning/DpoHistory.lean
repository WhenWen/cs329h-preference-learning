import PreferenceLearning.FitCalculus
import PreferenceLearning.ResponseBounds
import PreferenceLearning.HistoryFlow

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

private theorem smooth_dpo_on_pool (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι) (τ : ℝ)
    (p : (ι → ℝ) → Pool ι) (hp : ContDiff ℝ ∞ (fun x => (p x).mass)) :
    ContDiff ℝ ∞ (fun x => (dpoResponse P hP ρ τ (p x)).mass) := by
  apply contDiff_iff_contDiffAt.mpr
  intro x
  obtain ⟨r,⟨hc,_,hr,_⟩,_⟩ := weighted_ranking P hP (p x)
  obtain ⟨g,hg,_,he,_⟩ := fit_smooth_implicit hP (p x) r hr hc
  have hs : ContDiff ℝ ∞ (fun s => (response ρ τ s).mass) := by
    unfold response softmax
    fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  apply ((hs.contDiffAt.comp x (hg.comp x hp.contDiffAt))).congr_of_eventuallyEq
  filter_upwards [hp.continuous.continuousAt.tendsto.eventually he] with y hy
  exact congrArg Pool.mass (dpo_response_eq_fit hP ρ _ τ (hy.2 (p y) rfl))

private noncomputable def cutoff (l x : ℝ) :=
  l+(x-l)*Real.smoothTransition ((x-l)/l)

private theorem cutoff_pos {l : ℝ} (hl : 0 < l) (x : ℝ) : 0 < cutoff l x := by
  unfold cutoff
  rcases le_total x l with h|h
  · rw [Real.smoothTransition.zero_of_nonpos (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h) hl.le)]
    simpa using hl
  · exact add_pos_of_pos_of_nonneg hl (mul_nonneg (sub_nonneg.mpr h) (Real.smoothTransition.nonneg _))

private theorem cutoff_eq {l x : ℝ} (hl : 0 < l) (hx : 2*l ≤ x) : cutoff l x = x := by
  rw [cutoff,Real.smoothTransition.one_of_one_le ((one_le_div hl).mpr (by linarith))]; ring

private noncomputable def interiorPool (d : ι → ℝ) (hd : ∀ i,0 < d i) (x : ι → ℝ) : Pool ι where
  mass i := cutoff (d i/2) (x i) / ∑ j,cutoff (d j/2) (x j)
  positive i := div_pos (cutoff_pos (half_pos (hd i)) _) (sum_pos (fun j _ => cutoff_pos (half_pos (hd j)) _) univ_nonempty)
  total := by rw [← sum_div]; exact div_self (sum_pos (fun j _ => cutoff_pos (half_pos (hd j)) _) univ_nonempty).ne'

private theorem pool_eq (d : ι → ℝ) (hd : ∀ i,0 < d i) (p : Pool ι) (h : ∀ i,d i ≤ p.mass i) :
    interiorPool d hd p.mass = p := by
  have eqn j : cutoff (d j/2) (p.mass j) = p.mass j := cutoff_eq (half_pos (hd j)) (by linarith [h j])
  ext i
  simp [interiorPool,eqn,p.total]

private theorem smooth_interior (d : ι → ℝ) (hd : ∀ i,0 < d i) :
    ContDiff ℝ ∞ (fun x => (interiorPool d hd x).mass) := by
  have smooth i : ContDiff ℝ ∞ (fun x : ι → ℝ => cutoff (d i/2) (x i)) := by
    dsimp [cutoff]
    fun_prop
  apply contDiff_pi.mpr
  intro i
  apply (smooth i).div
  · exact ContDiff.sum fun j _ => smooth j
  · intro x
    exact (sum_pos (fun j _ => cutoff_pos (half_pos (hd j)) (x j)) univ_nonempty).ne'

/-- Smooth ambient extension of normalization, equal to ordinary normalization
whenever each coordinate exceeds its prescribed positive floor. -/
theorem smooth_normalize_above (d : ι → ℝ) (hd : ∀ i,0 < d i) :
    ∃ B : (ι → ℝ) → Pool ι, ContDiff ℝ ∞ (fun x => (B x).mass) ∧
      ∀ x, (∀ i,d i ≤ x i) → ∀ i,(B x).mass i=x i/∑ j,x j := by
  refine ⟨interiorPool d hd,smooth_interior d hd,fun x hx i => ?_⟩
  have eqn j : cutoff (d j/2) (x j)=x j := cutoff_eq (half_pos (hd j)) (by linarith [hx j])
  simp only [interiorPool,eqn]

/-- DPO history trajectories in the logarithmic clock. -/
def IsDpoHistory (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι) (τ : ℝ) (p : ℝ → Pool ι) : Prop :=
  ∀ t ≥ 0, HasDerivAt (fun s => (p s).mass) ((dpoResponse P hP ρ τ (p t)).mass-(p t).mass) t

omit [Nonempty ι] in
private theorem lower_along_history (p : ℝ → Pool ι) (b : ℝ → Pool ι)
    (hder : ∀ t ≥ 0, HasDerivAt (fun s => (p s).mass) ((b t).mass-(p t).mass) t)
    {d : ι → ℝ} (hp : ∀ i, d i ≤ (p 0).mass i) (hb : ∀ t ≥ 0, ∀ i, d i ≤ (b t).mass i)
    (t : ℝ) (ht : 0 ≤ t) (i : ι) : d i ≤ (p t).mass i := by
  let f := fun t => Real.exp t*((p t).mass i-d i)
  have der s (hs : 0 ≤ s) : HasDerivAt f (Real.exp s*((b s).mass i-d i)) s := by
    convert (Real.hasDerivAt_exp s).mul ((hasDerivAt_pi.mp (hder s hs) i).sub_const (d i)) using 1
    change _ = _ + _*((b s).mass i-(p s).mass i)
    ring
  have mon : MonotoneOn f (Ici 0) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0)
      (fun s hs => (der s hs).continuousAt.continuousWithinAt)
      (fun s hs => (der s (interior_subset hs)).hasDerivWithinAt)
      (fun s hs => mul_nonneg (Real.exp_pos _).le (sub_nonneg.mpr (hb s (interior_subset hs) i)))
  have h := mon self_mem_Ici ht ht
  dsimp [f] at h
  rw [Real.exp_zero,one_mul] at h
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right ((sub_nonneg.mpr (hp i)).trans h) (Real.exp_pos _))

/-- Every DPO history trajectory stays in a compact subset of the simplex interior.
A global solution exists from every full-support initialization. -/
theorem dpo_history_existence_confinement (P : ι → ι → ℝ) (hP : Admissible P) (ρ p₀ : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) :
    (∃ p : ℝ → Pool ι, p 0 = p₀ ∧ IsDpoHistory P hP ρ τ p) ∧
    ∃ K : Set (ι → ℝ), IsCompact K ∧ K ⊆ {x | x ∈ stdSimplex ℝ ι ∧ ∀ i,0 < x i} ∧
      ∀ p : ℝ → Pool ι, p 0 = p₀ → IsDpoHistory P hP ρ τ p → ∀ t ≥ 0, (p t).mass ∈ K := by
  classical
  obtain ⟨k,_,hk⟩ := exists_min_image univ (fun a : ι × ι => P a.1 a.2) univ_nonempty
  let δ := P k.1 k.2
  let R := (Fintype.card ι-1 : ℝ)/4 * Real.log ((1-δ)/δ)
  let d := fun i => min (p₀.mass i) (ρ.mass i*Real.exp (-R/τ))
  have hd i : 0 < d i := lt_min (p₀.positive i) (mul_pos (ρ.positive i) (Real.exp_pos _))
  have init i : d i ≤ p₀.mass i := min_le_left ..
  have floor (p : Pool ι) i : d i ≤ (dpoResponse P hP ρ τ p).mass i :=
    (min_le_right ..).trans (dpo_response_floor hP ρ p hτ (hP.pos _ _) (fun u v => hk (u,v) (mem_univ _)) i)
  let B := fun x => dpoResponse P hP ρ τ (interiorPool d hd x)
  have sm := smooth_dpo_on_pool P hP ρ τ (interiorPool d hd) (smooth_interior d hd)
  obtain ⟨p,h0,hder⟩ := smooth_pool_flow B p₀ ((sm.of_le (by simp)).sub contDiff_id)
  constructor
  · refine ⟨p,h0,fun t ht => ?_⟩
    have lo := lower_along_history p (fun t => B (p t).mass) hder (h0 ▸ init)
      (fun t _ i => floor _ i) t ht
    have eqn : B (p t).mass = dpoResponse P hP ρ τ (p t) := by simp [B,pool_eq d hd _ lo]
    simpa only [eqn] using hder t ht
  · refine ⟨stdSimplex ℝ ι ∩ Ici d,(isCompact_stdSimplex ℝ ι).inter_right isClosed_Ici,
      fun x hx => ⟨hx.1,fun i => (hd i).trans_le (hx.2 i)⟩,fun p hp h t ht => ?_⟩
    exact ⟨⟨fun i => ((p t).positive i).le,(p t).total⟩,lower_along_history p _ h (hp ▸ init)
      (fun t _ i => floor _ i) t ht⟩


omit [Nonempty ι] in
/-- Grönwall comparison of two histories in the ℓ¹ norm. The integrating factor
recovers the decay exponent 1−L, without differentiating an absolute value. -/
theorem history_distance_estimate (Q : Pool ι → Pool ι) {L : ℝ}
    (hL : ∀ x y, l1dist (Q x).mass (Q y).mass ≤ L*l1dist x.mass y.mass)
    (p q : ℝ → Pool ι)
    (hp : ∀ t ≥ 0, HasDerivAt (fun s => (p s).mass) ((Q (p t)).mass-(p t).mass) t)
    (hq : ∀ t ≥ 0, HasDerivAt (fun s => (q s).mass) ((Q (q t)).mass-(q t).mass) t)
    (t : ℝ) (ht : 0 ≤ t) :
    l1dist (p t).mass (q t).mass ≤ Real.exp ((L-1)*t)*l1dist (p 0).mass (q 0).mass := by
  let e := (PiLp.continuousLinearEquiv 1 ℝ (fun _ : ι => ℝ)).symm
  let f := fun s => Real.exp s • e ((p s).mass-(q s).mass)
  let g := fun s => Real.exp s • e ((Q (p s)).mass-(Q (q s)).mass)
  have ds s (hs : 0 ≤ s) : HasDerivAt f (g s) s := by
    have dv := e.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt s ((hp s hs).sub (hq s hs))
    convert (Real.hasDerivAt_exp s).smul dv using 1
    dsimp [g]
    simp only [map_sub,smul_sub]
    abel
  have normval (a b : Pool ι) : ‖e (a.mass-b.mass)‖ = l1dist a.mass b.mass := by
    rw [PiLp.norm_eq_of_L1]; rfl
  have fn s : ‖f s‖ = Real.exp s*l1dist (p s).mass (q s).mass := by
    dsimp only [f]
    rw [norm_smul,Real.norm_eq_abs,abs_of_pos (Real.exp_pos _),normval]
  have gn s : ‖g s‖ = Real.exp s*l1dist (Q (p s)).mass (Q (q s)).mass := by
    dsimp only [g]
    rw [norm_smul,Real.norm_eq_abs,abs_of_pos (Real.exp_pos _),normval]
  have h := norm_le_gronwallBound_of_norm_deriv_right_le (a := 0) (b := t)
    (fun u hu => (ds u hu.1).continuousAt.continuousWithinAt)
    (fun u hu => (ds u hu.1).hasDerivWithinAt) (le_refl ‖f 0‖)
    (ε := 0) (K := L) (fun u _ => by
      rw [gn,fn,add_zero,mul_left_comm]
      exact mul_le_mul_of_nonneg_left (hL _ _) (Real.exp_pos _).le) t ⟨ht,le_rfl⟩
  rw [gronwallBound_ε0,fn,fn,Real.exp_zero,one_mul,sub_zero] at h
  apply le_of_mul_le_mul_left (a := Real.exp t) _ (Real.exp_pos _)
  rw [← mul_assoc,← Real.exp_add,show t+(L-1)*t=L*t by ring]
  linarith only [h]

/-- For a contractive DPO response both the running pool and the instantaneous
policy converge globally. Time is the logarithmic averaging clock. -/
theorem contractive_dpo_history (P : ι → ι → ℝ) (hP : Admissible P) (ρ p₀ : Pool ι)
    {τ L : ℝ} (hτ : 0 < τ) (hc : L < 1)
    (hL : ∀ p q, l1dist (dpoResponse P hP ρ τ p).mass (dpoResponse P hP ρ τ q).mass ≤ L*l1dist p.mass q.mass) :
    ∃ z : Pool ι, IsDpoFixed P ρ τ z z ∧ (∃ p : ℝ → Pool ι, p 0 = p₀ ∧ IsDpoHistory P hP ρ τ p) ∧
      ∀ p : ℝ → Pool ι, p 0 = p₀ → IsDpoHistory P hP ρ τ p →
        (∀ t ≥ 0, l1dist (p t).mass z.mass ≤ Real.exp ((L-1)*t)*l1dist p₀.mass z.mass) ∧
        Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) ∧
        Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨z,hz,_⟩ := dpo_on_policy_target P hP ρ hτ
  obtain ⟨r,hr,hresp⟩ := hz
  have eqn : dpoResponse P hP ρ τ z = z := (dpo_response_eq_fit hP ρ z τ hr).trans (Pool.ext hresp)
  refine ⟨z,⟨r,hr,hresp⟩,(dpo_history_existence_confinement P hP ρ p₀ hτ).1,fun p h0 hp => ?_⟩
  have rate (t) (ht : 0 ≤ t) := history_distance_estimate (dpoResponse P hP ρ τ) hL p (fun _ => z)
    hp (fun u _ => by rw [eqn,sub_self]; exact hasDerivAt_const _ _) t ht
  simp only [h0] at rate
  have neg : Tendsto (fun t : ℝ => (L-1)*t) atTop atBot :=
    (tendsto_const_mul_atBot_of_neg (sub_neg.mpr hc)).mpr tendsto_id
  have decay : Tendsto (fun t : ℝ => Real.exp ((L-1)*t)*l1dist p₀.mass z.mass) atTop (𝓝 0) := by
    simpa using (Real.tendsto_exp_atBot.comp neg).mul_const (l1dist p₀.mass z.mass)
  have lim : Tendsto (fun t => l1dist (p t).mass z.mass) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds decay
      (.of_forall fun _ => sum_nonneg fun _ _ => abs_nonneg _) 
    filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht using rate t ht
  have coord (x : ℝ → Pool ι) (h : Tendsto (fun t => l1dist (x t).mass z.mass) atTop (𝓝 0)) :
      Tendsto (fun t => (x t).mass) atTop (𝓝 z.mass) := by
    apply tendsto_pi_nhds.mpr
    intro i
    apply tendsto_iff_dist_tendsto_zero.mpr
    apply squeeze_zero (fun _ => dist_nonneg) _ h
    intro t
    rw [Real.dist_eq]
    exact single_le_sum (fun j _ => abs_nonneg ((x t).mass j-z.mass j)) (mem_univ i)
  refine ⟨rate,coord p lim,coord _ ?_⟩
  apply squeeze_zero (fun _ => sum_nonneg fun _ _ => abs_nonneg _) _
    (by simpa using lim.const_mul L)
  intro t
  simpa [eqn] using hL (p t) z


private theorem linkSlope_cosh (x : ℝ) : linkSlope x = 2/(1+Real.cosh (4*x)) := by
  rw [linkSlope,link,Real.cosh_eq,Real.exp_neg]
  have h : 0 < Real.exp (4*x) := Real.exp_pos _
  field_simp
  ring

private theorem linkSlope_min {R x : ℝ} (hx : |x| ≤ R) : linkSlope R ≤ linkSlope x := by
  rw [linkSlope_cosh,linkSlope_cosh]
  apply div_le_div_of_nonneg_left (by norm_num) (by linarith [Real.cosh_pos (4*x)]) 
  apply add_le_add_right
  apply Real.cosh_le_cosh.mpr
  rw [abs_mul,abs_mul,abs_of_nonneg ((abs_nonneg _).trans hx)]
  gcongr

/-- The exact temperature criterion for the main paper's strong-regularization corollary:
the link slope is 4σ′(4R) in win-rate units. -/
theorem dpo_strong_history (P : ι → ι → ℝ) (hP : Admissible P) (ρ p₀ : Pool ι)
    {δ τ : ℝ} (hδ : 0 < δ) (hl : ∀ i j, δ ≤ P i j)
    (hτ : 2 / linkSlope ((Fintype.card ι-1 : ℝ)/4 * Real.log ((1-δ)/δ)) < τ) :
    ∃ z : Pool ι, IsDpoFixed P ρ τ z z ∧
      (∃ p : ℝ → Pool ι, p 0 = p₀ ∧ IsDpoHistory P hP ρ τ p) ∧
      ∀ p : ℝ → Pool ι, p 0 = p₀ → IsDpoHistory P hP ρ τ p →
        Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) ∧
        Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  let R := (Fintype.card ι-1 : ℝ)/4 * Real.log ((1-δ)/δ)
  let m := linkSlope R
  have hm : 0 < m := linkSlope_pos _
  have hpos : 0 < τ := lt_trans (div_pos (by norm_num : (0:ℝ)<2) hm) hτ
  have slope x y (hx : |x| ≤ R) (hy : |y| ≤ R) :
      ∃ a ≥ m, link x-link y = a*(x-y) := by
    have sec u v (hu : |u| ≤ R) (hv : |v| ≤ R) (huv : u < v) :
        ∃ a ≥ m, link v-link u = a*(v-u) := by
      obtain ⟨w,hw,he⟩ := exists_hasDerivAt_eq_slope link linkSlope huv
        (fun z _ => (link_derivative z).continuousAt.continuousWithinAt) (fun z _ => link_derivative z)
      exact ⟨_,linkSlope_min (abs_le.mpr ⟨(abs_le.mp hu).1.trans hw.1.le,hw.2.le.trans (abs_le.mp hv).2⟩),
        ((eq_div_iff (sub_pos.mpr huv).ne').mp he).symm⟩
    rcases lt_trichotomy x y with h|rfl|h
    · obtain ⟨a,ha,he⟩ := sec x y hx hy h
      exact ⟨a,ha,by linarith⟩
    · exact ⟨m,le_rfl,by simp⟩
    · exact sec y x hy hx h
  have range {μ : Pool ι} {r : ι → ℝ} (hr : IsFit P μ r) i j : |r i-r j| ≤ R :=
    abs_le.mpr ⟨by linarith [show r j-r i ≤ R from score_range hP hr hδ hl j i],score_range hP hr hδ hl i j⟩
  have bound (p q : Pool ι) : l1dist (dpoResponse P hP ρ τ p).mass (dpoResponse P hP ρ τ q).mass ≤
      (2/m/τ)*l1dist p.mass q.mass := by
    let r := (weighted_ranking P hP p).exists.choose
    let s := (weighted_ranking P hP q).exists.choose
    have hr : IsFit P p r := (weighted_ranking P hP p).exists.choose_spec.2.2.1
    have hs : IsFit P q s := (weighted_ranking P hP q).exists.choose_spec.2.2.1
    have err i j : |P i j-link (s i-s j)| ≤ 1 := by
      have lo : 0 < link (s i-s j) := by unfold link; positivity
      have hi : link (s i-s j) < 1 := by unfold link; apply (inv_lt_one₀ (by positivity)).mpr; linarith [Real.exp_pos (-(4*(s i-s j)))]
      exact abs_le.mpr ⟨by linarith [hP.pos i j],by linarith [hP.lt_one i j]⟩
    have h := response_l1_bound ρ hpos r s _ (fit_sensitivity hr hs hm
      (fun i j => slope _ _ (range hr i j) (range hs i j)) err)
    convert h using 1
    ring
  obtain ⟨z,hz,ex,h⟩ := contractive_dpo_history P hP ρ p₀ hpos ((div_lt_one hpos).mpr hτ) bound
  exact ⟨z,hz,ex,fun p hp hd => (h p hp hd).2⟩

/-- At fixed positive temperature, sufficiently weak preferences give a global
history-averaging guarantee for every interior start. -/
theorem dpo_weak_history {τ : ℝ} (hτ : 0 < τ) :
    ∃ d > 0, ∀ (P : ι → ι → ℝ) (hP : Admissible P), (∀ i j, |P i j-1/2| ≤ d/2) →
      ∀ ρ p₀ : Pool ι, ∃ z : Pool ι, IsDpoFixed P ρ τ z z ∧
        (∃ p : ℝ → Pool ι, p 0 = p₀ ∧ IsDpoHistory P hP ρ τ p) ∧
        ∀ p : ℝ → Pool ι, p 0 = p₀ → IsDpoHistory P hP ρ τ p →
          Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) ∧
          Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨K,hK,hLip⟩ := dpo_weak_lipschitz (ι := ι)
  let d := min (1/2:ℝ) (τ/(2*K))
  have hd : 0 < d := lt_min (by norm_num) (by positivity)
  have small : K*d/τ < 1 := by
    apply (div_lt_one hτ).mpr
    have h := (le_div_iff₀ (by positivity : 0 < 2*K)).mp (show d ≤ τ/(2*K) from min_le_right ..)
    linarith
  refine ⟨d,hd,fun P hP hclose ρ p₀ => ?_⟩
  have bound (p q : Pool ι) := hLip P hP d ⟨hd.le,min_le_left ..⟩ hclose ρ p q _ _
    (weighted_ranking P hP p).exists.choose_spec.2.2.1 (weighted_ranking P hP q).exists.choose_spec.2.2.1 τ hτ
  obtain ⟨z,hz,ex,h⟩ := contractive_dpo_history P hP ρ p₀ hτ small bound
  exact ⟨z,hz,ex,fun p hp hd => (h p hp hd).2⟩

end PreferenceLearning
