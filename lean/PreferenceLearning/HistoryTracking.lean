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
theorem history_fit_speed {P : ι → ι → ℝ} (hP : Admissible P) :
    ∃ B ≥ 0, ∀ (μ p : ℝ → Pool ι),
      (∀ t ≥ 0, ∀ i, HasDerivAt (fun u => (μ u).mass i)
        (((p t).mass i-(μ t).mass i)/(1+t)) t) →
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
  let z := fun i => ((p t).mass i-(μ t).mass i)/(1+t)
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
  have htime : 0 < 1+t := by linarith
  have sz : (∑ i,|z i|) ≤ n/(1+t) := calc
    _ ≤ ∑ _i : ι,1/(1+t) := sum_le_sum fun i _ => by
      rw [show |z i| = |(p t).mass i-(μ t).mass i|/(1+t) by simp [z,abs_div,abs_of_pos htime]]
      apply div_le_div_of_nonneg_right _ htime.le
      exact abs_le.mpr ⟨by linarith [mass (μ t) i,(p t).positive i],by linarith [mass (p t) i,(μ t).positive i]⟩
    _ = _ := by simp [n,nsmul_eq_mul,div_eq_mul_inv]
  apply centered_le_of_osc sumzero
  intro i j
  calc _ ≤ 2*1/m*∑ i,|z i| := hbound z 1 m hm err slope i j
       _ ≤ 2*1/m*(n/(1+t)) := by gcongr
       _ = _ := by ring

end PreferenceLearning
