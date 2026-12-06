import PreferenceLearning.PlanarOrbitAttraction
import PreferenceLearning.PlanarCirculation

namespace PreferenceLearning.Planar
open Set Filter MeasureTheory Finset
open scoped Topology ContDiff

private theorem exact_periodic_constant (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items)
    {β T : ℝ} (hT : 0 < T) (exactP : (∑ i, logOdds (cyclicProb P i)) = 0)
    (γ : ℝ → Point) (inside : ∀ t, γ t ∈ triangle)
    (dγ : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) : ∀ t, γ t=γ 0 := by
  obtain ⟨r,hr⟩ := (exact_iff_logOdds P hP).2 exactP
  let τ := β/4
  let q := ((response ρ τ r).mass 0,(response ρ τ r).mass 1)
  have field t : planarFlow P hP ρ β (γ t)=q-γ t := by
    have fit := ((pool_independent_iff_exact P r).mpr hr) (poolAt (γ t))
    have h := planar_flow_eq_dpo P hP ρ (poolAt (γ t)) τ (γ t) (inside t) (poolAt_mass (inside t))
    rw [dpo_response_eq_fit hP ρ _ τ fit,show 4*τ=β by dsimp [τ]; ring] at h
    exact h
  have d t : HasDerivAt γ (q-γ t) t := field t ▸ dγ t
  let F := fun t => Real.exp t • (γ t-q)
  have zero t : HasDerivAt F 0 t := by
    convert (Real.hasDerivAt_exp t).smul ((d t).sub_const q) using 1
    change 0=Real.exp t • (q-γ t)+Real.exp t • (γ t-q)
    rw [← smul_add]; simp
  have const t : F t=F 0 := is_const_of_deriv_eq_zero (fun t => (zero t).differentiableAt)
    (fun t => (zero t).deriv) t 0
  have atT := const T
  have h0 : γ T=γ 0 := by simpa using per 0
  simp only [F,h0,Real.exp_zero,one_smul] at atT
  have prod : (Real.exp T-1) • (γ 0-q)=0 := by rw [sub_smul,one_smul,atT,sub_self]
  have init : γ 0=q := sub_eq_zero.mp ((smul_eq_zero.mp prod).resolve_left (sub_ne_zero.mpr (Real.one_lt_exp_iff.mpr hT).ne'))
  intro t
  have h := const t
  simpa [F,init,Real.exp_ne_zero,sub_eq_zero] using h

/-- A least positive period excludes every earlier return to the initial
point, by uniqueness for the same vector field along the entire closed orbit. -/
private theorem first_of_least_period (f : Point → Point) (U : Set Point) (hU : IsOpen U)
    (hf : ∀ x ∈ U, ContDiffAt ℝ ∞ f x) (γ : ℝ → Point) (inside : ∀ t, γ t ∈ U)
    (dγ : ∀ t, HasDerivAt γ (f (γ t)) t) {T : ℝ} (hT : 0 < T) (per : Function.Periodic γ T)
    (least : ∀ t > 0, Function.Periodic γ t → T ≤ t) :
    ∀ t ∈ Ioo 0 T, γ t ≠ γ 0 := by
  have compact : IsCompact (range γ) := by
    rw [← per.image_Icc hT 0]
    exact isCompact_Icc.image (continuous_iff_continuousAt.mpr fun t => (dγ t).continuousAt)
  obtain ⟨F,hF,cF,same⟩ := localize_field f U _ hU compact (range_subset_iff.mpr inside) hf
  have d t : HasDerivAt γ (F (γ t)) t := (same.self_of_nhdsSet (mem_range_self t)).symm ▸ dγ t
  obtain ⟨K,hK⟩ := ContDiff.lipschitzWith_of_hasCompactSupport cF hF (by simp)
  intro t ht eq
  have iden := ODE_solution_unique_univ (v := fun _ => F) (s := fun _ => univ)
    (f := fun x => γ (x+t)) (g := γ) (t₀ := 0) (fun _ => hK.lipschitzOnWith)
    (fun x => ⟨by simpa using (d (x+t)).scomp x ((hasDerivAt_id x).add_const t),mem_univ _⟩)
    (fun x => ⟨d x,mem_univ _⟩) (by simpa using eq)
  exact ht.2.not_ge (least t ht.1 (congrFun iden))

/-- Main appendix multiplier lemma. From the actual three-option DPO ODE and
the least positive period, construct the first return on a transverse line,
prove its exact derivative and strict numerical bound, and obtain an open
attracting neighbourhood of the entire cycle. -/
theorem dpo_periodic_multiplier_attraction (P : Items → Items → ℝ) (hP : Admissible P)
    (ρ : Pool Items) {β T : ℝ} (hβ : 0 < β) (hT : 0 < T)
    (γ : ℝ → Point) (inside : ∀ t, γ t ∈ triangle)
    (dγ : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) (least : ∀ t > 0, Function.Periodic γ t → T ≤ t) :
    let f := planarFlow P hP ρ β
    ∃ (v : Point) (X : Point → Point) (time R : ℝ → ℝ),
      IsOrbitSection f triangle γ T v X ∧ IsFirstSectionReturn X T time R ∧
      ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence f (γ t))) 0 ∧
      0 < deriv R 0 ∧ deriv R 0 < Real.exp (-2*T) ∧ Real.exp (-2*T) < 1 ∧
      LocallyAttractingOrbit f triangle γ := by
  intro f
  have op : IsOpen triangle := by
    apply IsOpen.inter (isOpen_lt continuous_const continuous_fst)
    exact (isOpen_lt continuous_const continuous_snd).inter
      (isOpen_lt continuous_const (continuous_const.sub continuous_fst |>.sub continuous_snd))
  have smooth x (hx : x ∈ triangle) : ContDiffAt ℝ ∞ f x := flow_smooth P hP ρ β hx
  have first := first_of_least_period f triangle op smooth γ inside dγ hT per least
  have nonconst : ∃ a b, γ a ≠ γ b := ⟨T/2,0,first _ ⟨half_pos hT,half_lt_self hT⟩⟩
  have hn : (∑ i, logOdds (cyclicProb P i)) ≠ 0 := by
    intro ex
    exact (first _ ⟨half_pos hT,half_lt_self hT⟩) (exact_periodic_constant P hP ρ hT ex γ inside dγ per _)
  obtain ⟨v,X,time,R,sec,ret,ct,cr,der⟩ := dpo_periodic_first_return P hP ρ β γ inside dγ hT per first
  have bound := Real.exp_lt_exp.mpr (periodic_divergence_lt P hP ρ hβ hT hn γ inside dγ per nonconst)
  have small : Real.exp (-2*T)<1 := Real.exp_lt_one_iff.mpr (by linarith)
  exact ⟨v,X,time,R,sec,ret,ct,cr,der,der.deriv ▸ Real.exp_pos _,der.deriv ▸ bound,small,
    periodic_orbit_attracting f triangle op smooth γ inside dγ hT per first (bound.trans small)⟩


/-- The same multiplier and attraction hold on every prescribed transverse
line through the orbit, after shortening the section about its crossing. -/
theorem dpo_periodic_multiplier_on_transverse_segment (P : Items → Items → ℝ) (hP : Admissible P)
    (ρ : Pool Items) {β T : ℝ} (hβ : 0 < β) (hT : 0 < T)
    (γ : ℝ → Point) (inside : ∀ t, γ t ∈ triangle)
    (dγ : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    (per : Function.Periodic γ T) (least : ∀ t > 0, Function.Periodic γ t → T ≤ t)
    (v : Point) (transverse : signedArea (planarFlow P hP ρ β (γ 0)) v ≠ 0) :
    let f := planarFlow P hP ρ β
    ∃ (X : Point → Point) (time R : ℝ → ℝ),
      IsOrbitSection f triangle γ T v X ∧ IsFirstSectionReturn X T time R ∧
      ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence f (γ t))) 0 ∧
      0 < deriv R 0 ∧ deriv R 0 < Real.exp (-2*T) ∧ Real.exp (-2*T) < 1 ∧
      LocallyAttractingOrbit f triangle γ := by
  intro f
  have op : IsOpen triangle := by
    apply IsOpen.inter (isOpen_lt continuous_const continuous_fst)
    exact (isOpen_lt continuous_const continuous_snd).inter
      (isOpen_lt continuous_const (continuous_const.sub continuous_fst |>.sub continuous_snd))
  have smooth x (hx : x ∈ triangle) : ContDiffAt ℝ ∞ f x := flow_smooth P hP ρ β hx
  have first := first_of_least_period f triangle op smooth γ inside dγ hT per least
  obtain ⟨X,time,R,sec,ret,ct,cr,der⟩ := periodic_orbit_first_return_on_segment f triangle op smooth
    γ inside dγ hT per first v (fun _ => transverse)
  obtain ⟨_,_,_,R₀,_,_,_,_,der₀,pos₀,bd₀,subunit,attr⟩ :=
    dpo_periodic_multiplier_attraction P hP ρ hβ hT γ inside dγ per least
  have eq : deriv R 0=deriv R₀ 0 := der.deriv.trans der₀.deriv.symm
  exact ⟨X,time,R,sec,ret,ct,cr,der,eq ▸ pos₀,eq ▸ bd₀,subunit,attr⟩

end PreferenceLearning.Planar
