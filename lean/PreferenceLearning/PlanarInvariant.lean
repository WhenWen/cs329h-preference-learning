import PreferenceLearning.PlanarHistory
import PreferenceLearning.HistoryLaSalle
import PreferenceLearning.BradleyTerryHistory

namespace PreferenceLearning.Planar

open Finset Set Filter
open scoped Topology

/-- A right-constant trajectory has zero velocity even at the initial instant. -/
theorem velocity_zero_of_constant_after {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {q : ℝ → V} {t : ℝ} {v : V} (hd : HasDerivAt q v t)
    (he : ∀ s ≥ t, q s = q t) : v = 0 := by
  have z : HasDerivWithinAt q 0 (Ici t) t := (hasDerivWithinAt_const t _ (q t)).congr he rfl
  exact (hd.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ici t)).symm.trans
    (z.derivWithin (uniqueDiffWithinAt_Ici t))

/-- An entire forward non-BT history on the angular nullcline is stationary.
Its angle is constant and strict radial monotonicity fixes the radius at that
angle. -/
theorem nullcline_history_fixed {P : Items → Items → ℝ} {hP : Admissible P} {ρ : Pool Items}
    {τ : ℝ} (hτ : 0<τ) (hn : (∑ i,logOdds (cyclicProb P i)) ≠ 0)
    {p : ℝ → Pool Items} (hp : IsDpoHistory P hP ρ τ p)
    (hd : ∀ t ≥ 0, HasDerivAt (fun s => (historyChart (project (p s).mass)).2) 0 t)
    (hz : ∀ t ≥ 0, let w := historyChart (project (p t).mass)
      angularSignal P hP ρ (4*τ) w.2 w.1 = 0) :
    IsDpoFixed P ρ τ (p 0) (p 0) := by
  let u := fun t => historyChart (project (p t).mass)
  have mem t := chart_mem (pool_coordinates (p t)).1
  have angular t (ht : 0 ≤ t) : (u t).2 = (u 0).2 :=
    constant_of_has_deriv_right_zero (a := 0) (b := t)
      (fun s hs => (hd s hs.1).continuousAt.continuousWithinAt)
      (fun s hs => (hd s hs.1).hasDerivWithinAt) t ⟨ht,le_rfl⟩
  obtain ⟨e,sign⟩ : ∃ e : ℝ, ∀ x, 0 < e*scalar P hP x := by
    have signs x := (scalar_residual P hP (poolAt x) (fitted P hP x)
      (weighted_ranking P hP (poolAt x)).exists.choose_spec.2.2.1).2.2
    rcases lt_or_gt_of_ne hn with h|h
    · exact ⟨1,fun x => by simpa using (show 0<scalar P hP x from (signs x).1.mpr h)⟩
    · exact ⟨-1,fun x => by simpa using (show scalar P hP x<0 from (signs x).2.mpr h)⟩
  have ord := (radial_order P hP ρ (mul_pos (by norm_num : (0:ℝ)<4) hτ)
    (mem 0).2 (fun _ _ => sign _)).2.injOn
  have constant (t : ℝ) (ht : 0 ≤ t) : (p t).mass=(p 0).mass := by
    have ht0 : angularSignal P hP ρ (4*τ) (u 0).2 (u t).1 = 0 := by
      rw [← angular t ht]
      exact hz t ht
    have rr : (u t).1=(u 0).1 := ord (mem t).1 (mem 0).1 (by
      change e*angularSignal P hP ρ (4*τ) (u 0).2 (u t).1 = e*angularSignal P hP ρ (4*τ) (u 0).2 (u 0).1
      rw [ht0,show
      angularSignal P hP ρ (4*τ) (u 0).2 (u 0).1=0 from hz 0 le_rfl])
    have pte := polar_chart (pool_coordinates (p t)).1
    change polar (u t).2 (u t).1 = _ at pte
    rw [rr,angular t ht,polar_chart (pool_coordinates (p 0)).1] at pte
    exact (pool_coordinates (p t)).2.symm.trans ((congrArg masses pte.symm).trans (pool_coordinates (p 0)).2)
  have fixed := sub_eq_zero.mp (velocity_zero_of_constant_after (hp 0 le_rfl) constant)
  obtain ⟨r,⟨_,_,fit,_⟩,_⟩ := weighted_ranking P hP (p 0)
  rw [dpo_response_eq_fit hP ρ _ τ fit] at fixed
  exact ⟨r,fit,fixed⟩


/-- For any given interior trajectory, a differentiable energy on its confined
region suffices. The zero-dissipation set is characterized by its angular
velocity rather than by assuming trajectories there are stationary. -/
theorem converge_of_angular_dissipation {P : Items → Items → ℝ} {hP : Admissible P}
    {ρ z : Pool Items} {τ : ℝ} (hτ : 0<τ) (hz : IsDpoFixed P ρ τ z z)
    (hn : (∑ i,logOdds (cyclicProb P i)) ≠ 0)
    {p : ℝ → Pool Items} (hp : IsDpoHistory P hP ρ τ p)
    {K : Set (Items → ℝ)} (hc : IsCompact K) (hi : ∀ x ∈ K, ∃ q : Pool Items,q.mass=x)
    (stay : ∀ t ≥ 0, (p t).mass ∈ K)
    (E : Point → ℝ) (V : Point → Point)
    (vel : ∀ (q : ℝ → Pool Items), IsDpoHistory P hP ρ τ q →
      ∀ t ≥ 0, let u := fun s => historyChart (project (q s).mass)
        HasDerivAt u (V (u t)) t)
    (diss : ∀ x ∈ K, let u := historyChart (project x)
      DifferentiableAt ℝ E u ∧ fderiv ℝ E u (V u) ≤ 0 ∧
      (fderiv ℝ E u (V u) = 0 → (V u).2=0 ∧ angularSignal P hP ρ (4*τ) u.2 u.1=0)) :
    Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) := by
  let C := fun x => historyChart (project x)
  let A := fun x => E (C x)
  let rate := fun x => fderiv ℝ E (C x) (V (C x))
  have diff (q : ℝ → Pool Items) (hq : IsDpoHistory P hP ρ τ q) (t : ℝ)
      (ht : 0 ≤ t) (hk : (q t).mass ∈ K) :
      HasDerivAt (fun s => A (q s).mass) (rate (q t).mass) t :=
    (diss _ hk).1.hasFDerivAt.comp_hasDerivAt t (vel q hq t ht)
  apply dpo_history_lasalle hτ p hp hc hi stay A
  · rintro x hx
    obtain ⟨q,rfl⟩ := hi x hx
    exact ((diss _ hx).1.continuousAt.comp (x := q.mass) (f := C)
      ((chart_continuous (pool_coordinates q).1).comp project_continuous.continuousAt)).continuousWithinAt
  · exact antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
      (fun t ht => (diff p hp t ht (stay t ht)).continuousAt.continuousWithinAt)
      (fun t ht => (diff p hp t (interior_subset ht) (stay t (interior_subset ht))).hasDerivWithinAt)
      (fun t ht => (diss _ (stay t (interior_subset ht))).2.1)
  · intro q hq hK flat
    have hzero t (ht : 0 ≤ t) := (diss _ (hK t ht)).2.2
      (velocity_zero_of_constant_after (diff q hq t ht (hK t ht))
        (fun s hs => (flat s (ht.trans hs)).trans (flat t ht).symm))
    apply dpo_on_policy_unique hP hτ _ hz
    apply nullcline_history_fixed hτ hn hq
    · intro t ht
      have hd : HasDerivAt (fun s => (C (q s).mass).2) (V (C (q t).mass)).2 t := (vel q hq t ht).snd
      rwa [(hzero t ht).1] at hd
    · exact fun t ht => (hzero t ht).2

end PreferenceLearning.Planar
