import PreferenceLearning.PlanarOrbitReturn

namespace PreferenceLearning.Planar
open Set Filter Metric MeasureTheory Finset
open scoped Topology ContDiff

/-- Attraction on a two-sided section gives attraction throughout the
continuous-time excursions between returns. These forward paths stay in
the original ODE domain and solve its equation for every positive time. -/
theorem section_orbit_attraction (f : Point → Point) (U : Set Point) (γ : ℝ → Point)
    {T : ℝ} (hT : 0 < T) (v : Point) (X : Point → Point) (time R : ℝ → ℝ)
    (sectionData : IsOrbitSection f U γ T v X) (ret : IsFirstSectionReturn X T time R)
    (ct : ContinuousAt time 0) {m : ℝ} (hm : m ∈ Ioo (0:ℝ) 1) (dR : HasDerivAt R m 0) :
    ∃ a > 0, ∀ s, |s| < a →
      (∀ t ≥ 0, X (t,s) ∈ U ∧ HasDerivAt (fun t => X (t,s)) (f (X (t,s))) t) ∧
      Tendsto (fun t => infDist (X (t,s)) (range γ)) atTop (𝓝 0) := by
  obtain ⟨on,_,_,sm,shift,_,b,hb,valid⟩ := sectionData
  obtain ⟨t0,r0,_,_,a,ha,_,hit⟩ := ret
  obtain ⟨c,hc,q,hq,contract⟩ := attracting_section_iterates R r0 hm dR
  have closeTime : ∀ᶠ s in 𝓝 0, T/2 < time s ∧ time s < T+1 :=
    ct (Ioo_mem_nhds (by rw [t0]; linarith) (by rw [t0]; linarith))
  obtain ⟨r,hr,timeBound⟩ := Metric.eventually_nhds_iff.mp closeTime
  let δ := min (min a b) (min c r)
  have dp : 0 < δ := lt_min (lt_min ha hb) (lt_min hc hr)
  refine ⟨δ,dp,fun s hs => ?_⟩
  let S := fun n : ℕ => R^[n] s
  obtain ⟨dec,toZero⟩ := contract s (hs.trans_le ((min_le_right ..).trans (min_le_left c r)))
  have near n : |S n| < δ := ((dec n).1.trans (mul_le_of_le_one_left (abs_nonneg _)
    (pow_le_one₀ hq.1.le hq.2.le))).trans_lt hs
  have tbd n : T/2 < time (S n) ∧ time (S n) < T+1 := timeBound (y := S n) (by
    simp only [Real.dist_eq,sub_zero]; exact (near n).trans_le ((min_le_right ..).trans (min_le_right c r)))
  let tN := fun n => ∑ j ∈ range n, time (S j)
  have tSucc n : tN (n+1)=tN n+time (S n) := sum_range_succ ..
  have inc : StrictMono tN := strictMono_nat_of_lt_succ (fun n => by rw [tSucc]; linarith [(tbd n).1])
  have unbounded (t : ℝ) : ∃ n, t < tN n := by
    obtain ⟨n,hn⟩ := exists_nat_gt (t/(T/2))
    have hlarge := (div_lt_iff₀ (half_pos hT)).mp hn
    have le : (n:ℝ)*(T/2) ≤ tN n := by
      simpa [tN] using (sum_le_sum (s := range n) (fun j _ => (tbd j).1.le))
    exact ⟨n,hlarge.trans_le le⟩
  have brackets (t : ℝ) (ht : 0 ≤ t) : ∃ n, tN n ≤ t ∧ t < tN (n+1) := by
    have H := unbounded t
    have hfind := Nat.find_spec H
    cases eqn : Nat.find H with
    | zero => rw [eqn] at hfind; simp [tN] at hfind; linarith
    | succ n =>
      refine ⟨n,le_of_not_gt (Nat.find_min H (by rw [eqn]; exact Nat.lt_succ_self n)),?_⟩
      rwa [eqn] at hfind
  have restart (n : ℕ) (t : ℝ) : X (t+tN n,s)=X (t,S n) := by
    induction n generalizing t with
    | zero => simp [S,tN]
    | succ n ih =>
      rw [tSucc,show t+(tN n+time (S n))=(t+time (S n))+tN n by ring,ih]
      have H := hit (S n) ((near n).trans_le ((min_le_left ..).trans (min_le_left a b)))
      simpa only [S,Function.iterate_succ_apply'] using shift _ _ _ H.2.2.1 t
  have excursion t n (left : tN n ≤ t) (right : t < tN (n+1)) : t-tN n ∈ Icc 0 (T+1) := by
    rw [tSucc] at right
    exact ⟨sub_nonneg.mpr left,by linarith [(tbd n).2]⟩
  constructor
  · intro t ht
    obtain ⟨n,lo,hi⟩ := brackets t ht
    let h := t-tN n
    have heq : h+tN n=t := sub_add_cancel ..
    have patch := valid (S n) ((near n).trans_le ((min_le_left ..).trans (min_le_right a b))) h (excursion t n lo hi)
    have state : X (t,s)=X (h,S n) := heq ▸ restart n h
    refine ⟨state ▸ patch.1,?_⟩
    have same : (fun x : ℝ => X (x,s))=(fun x => X (x-tN n,S n)) :=
      funext fun x => by simpa using restart n (x-tN n)
    rw [same,state]
    simpa [h,Function.comp_def] using patch.2.scomp t ((hasDerivAt_id t).sub_const (tN n))
  · apply Metric.tendsto_nhds.mpr
    intro ε he
    have uniform : ∀ᶠ u : ℝ in 𝓝 0, ∀ h ∈ Icc 0 (T+1), infDist (X (h,u)) (range γ) < ε := by
      apply isCompact_Icc.eventually_forall_of_forall_eventually
      intro h _
      have cc : Continuous (fun z : Point => infDist (X (z.2,z.1)) (range γ)) :=
        (continuous_infDist_pt _).comp (sm.continuous.comp (continuous_snd.prodMk continuous_fst))
      exact cc.continuousAt (x := (0,h)).eventually_lt continuousAt_const
        (by simpa [on,infDist_zero_of_mem (mem_range_self h)] using he)
    obtain ⟨N,hN⟩ := eventually_atTop.mp (toZero uniform)
    filter_upwards [eventually_ge_atTop (tN N)] with t ht
    have nt : 0 ≤ t := (by simpa [tN] using inc.monotone (Nat.zero_le N) : 0 ≤ tN N).trans ht
    obtain ⟨n,lo,hi⟩ := brackets t nt
    have ord : N ≤ n := by
      by_contra! no
      exact hi.not_ge ((inc.monotone no).trans ht)
    have goal := hN n ord (t-tN n) (excursion t n lo hi)
    rw [← restart n (t-tN n),sub_add_cancel] at goal
    simpa [Real.dist_eq,abs_of_nonneg infDist_nonneg] using goal


/-- Local orbital attraction in an open neighbourhood of the entire closed
orbit. An interior trajectory satisfies the original equation at all future
times and converges in distance to the orbit. -/
def LocallyAttractingOrbit (f : Point → Point) (U : Set Point) (γ : ℝ → Point) : Prop :=
  ∀ᶠ x in 𝓝ˢ (range γ),
    (∃ z : ℝ → Point, z 0=x ∧ ∀ t ≥ 0, z t ∈ U ∧ HasDerivAt z (f (z t)) t) ∧
    ∀ z : ℝ → Point, z 0=x →
      (∀ t ≥ 0,z t ∈ U ∧ HasDerivAt z (f (z t)) t) →
      Tendsto (fun t => infDist (z t) (range γ)) atTop (𝓝 0)

private theorem interior_unique (f : Point → Point) (U : Set Point) (hU : IsOpen U)
    (hf : ∀ x ∈ U, ContDiffAt ℝ ∞ f x) (z w : ℝ → Point)
    (dz : ∀ t ≥ 0,z t ∈ U ∧ HasDerivAt z (f (z t)) t)
    (dw : ∀ t ≥ 0,w t ∈ U ∧ HasDerivAt w (f (w t)) t) (init : z 0=w 0) :
    ∀ t ≥ 0,z t=w t := by
  intro t ht
  let K := z '' Icc 0 t ∪ w '' Icc 0 t
  have kc : IsCompact K := (isCompact_Icc.image_of_continuousOn
    (fun x hx => (dz x hx.1).2.continuousAt.continuousWithinAt)).union
    (isCompact_Icc.image_of_continuousOn (fun x hx => (dw x hx.1).2.continuousAt.continuousWithinAt))
  have inside : K ⊆ U := by
    rintro p (⟨x,hx,rfl⟩|⟨x,hx,rfl⟩)
    · exact (dz x hx.1).1
    · exact (dw x hx.1).1
  obtain ⟨F,sm,cF,near⟩ := localize_field f U K hU kc inside hf
  obtain ⟨L,hL⟩ := ContDiff.lipschitzWith_of_hasCompactSupport cF sm (by simp)
  have same p (hp : p ∈ K) : F p=f p := (near.filter_mono (nhds_le_nhdsSet hp)).eq_of_nhds
  apply ODE_solution_unique (b := t) (v := fun _ => F) (fun _ => hL)
    (fun x hx => (dz x hx.1).2.continuousAt.continuousWithinAt) _
    (fun x hx => (dw x hx.1).2.continuousAt.continuousWithinAt) _ init ⟨ht,le_rfl⟩
  · intro x hx
    change HasDerivWithinAt z (F (z x)) (Ici x) x
    rw [same (z x) (Or.inl (mem_image_of_mem _ (Ico_subset_Icc_self hx)))]
    exact (dz x hx.1).2.hasDerivWithinAt
  · intro x hx
    change HasDerivWithinAt w (F (w x)) (Ici x) x
    rw [same (w x) (Or.inr (mem_image_of_mem _ (Ico_subset_Icc_self hx)))]
    exact (dw x hx.1).2.hasDerivWithinAt

/-- A multiplier strictly between zero and one attracts a full open
neighbourhood of a prime periodic orbit. -/
theorem periodic_orbit_attracting (f : Point → Point) (U : Set Point) (hU : IsOpen U)
    (hf : ∀ x ∈ U, ContDiffAt ℝ ∞ f x) (γ : ℝ → Point) (inU : ∀ t, γ t ∈ U)
    (dγ : ∀ t, HasDerivAt γ (f (γ t)) t) {T : ℝ} (hT : 0 < T) (period : Function.Periodic γ T)
    (first : ∀ t ∈ Ioo 0 T, γ t ≠ γ 0)
    (hm : Real.exp (∫ t in (0:ℝ)..T, divergence f (γ t)) < 1) :
    LocallyAttractingOrbit f U γ := by
  obtain ⟨v,X,time,R,sec,ret,ct,_,der⟩ := periodic_orbit_first_return f U hU hf γ inU dγ hT period first
  obtain ⟨a,ha,attract⟩ := section_orbit_attraction f U γ hT v X time R sec ret ct.continuousAt ⟨Real.exp_pos _,hm⟩ der
  apply mem_nhdsSet_iff_forall.mpr
  rintro _ ⟨t,rfl⟩
  obtain ⟨u,hu,eq⟩ := period.exists_mem_Ioc hT t 0
  rw [eq,← sec.2.2.2.2.2.1 u]
  have near : ∀ᶠ z : Point in 𝓝 (u,0), 0 < z.1 ∧ |z.2| < a :=
    (continuousAt_const.eventually_lt continuousAt_fst hu.1).and
      (continuousAt_snd.abs.eventually_lt continuousAt_const (by simpa using ha))
  apply Filter.eventually_map.mpr
  filter_upwards [near] with z hz
  let path := fun h => X (h+z.1,z.2)
  have eq0 : path 0 = X z := by simp [path]
  have A := attract z.2 hz.2
  have dp h (hp : 0 ≤ h) : path h ∈ U ∧ HasDerivAt path (f (path h)) h := by
    have data := A.1 (h+z.1) (by linarith [hz.1])
    refine ⟨data.1,?_⟩
    simpa [path,Function.comp_def] using data.2.scomp h ((hasDerivAt_id h).add_const z.1)
  refine ⟨⟨path,eq0,dp⟩,fun w start dw => ?_⟩
  have conv := A.2.comp (tendsto_atTop_add_const_right atTop z.1 (tendsto_id : Tendsto (fun x : ℝ => x) atTop atTop))
  apply conv.congr'
  filter_upwards [eventually_ge_atTop (0:ℝ)] with h hh
  exact congrArg (fun x => infDist x (range γ)) (interior_unique f U hU hf path w dp dw (eq0.trans start.symm) h hh)

end PreferenceLearning.Planar
