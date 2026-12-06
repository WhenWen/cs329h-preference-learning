import PreferenceLearning.PlanarInvariant
import PreferenceLearning.PlanarFlux
import PreferenceLearning.DpoHistoryClock

namespace PreferenceLearning.Planar

open Set Filter Finset
open scoped Topology

/-- Apply a local energy on a rectangle strictly enclosing the projected orbit.
Compact interior confinement allows the rectangle to depend on the start. -/
theorem three_item_limit_of_rectangular_energy
    {P : Items → Items → ℝ} {hP : Admissible P} {ρ z : Pool Items} {τ : ℝ}
    (hτ : 0<τ) (hz : IsDpoFixed P ρ τ z z) (hn : (∑ i,logOdds (cyclicProb P i)) ≠ 0)
    (energies : ∀ a b l u : ℝ, 0<a → a<b → b<1 → 0<l → l<u → u<1 →
      ∃ E : Point → ℝ, ∀ w : Point, w.1 ∈ Ioo a b → w.2 ∈ Ioo l u →
        let f := planarFlow P hP ρ (4*τ)
        let d := fderiv ℝ E w (polarVelocity f w)
        DifferentiableAt ℝ E w ∧ d ≤ 0 ∧ (angularVelocity f w ≠ 0 → d < 0))
    {p : ℝ → Pool Items} (hp : IsDpoHistory P hP ρ τ p) :
    Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) := by
  obtain ⟨K,hK,inside,mem⟩ := (dpo_history_existence_confinement P hP ρ (p 0) hτ).2
  have hi (x) (hx : x ∈ K) : ∃ q : Pool Items, q.mass=x := ⟨⟨x,(inside hx).2,(inside hx).1.2⟩,rfl⟩
  have stay := mem p rfl hp
  obtain ⟨a,b,l,u,ha,hab,hb,hl,hlu,hu,rect⟩ := history_chart_rectangle hK ⟨_,stay 0 le_rfl⟩ hi
  obtain ⟨E,hE⟩ := energies a b l u ha hab hb hl hlu hu
  let f := planarFlow P hP ρ (4*τ)
  apply converge_of_angular_dissipation hτ hz hn hp hK hi stay E (polarVelocity f)
  · intro q hq t ht
    have d := history_chart_deriv hq ht
    simpa only [polarVelocity,radialVelocity,angularVelocity,polar_chart (pool_coordinates (q t)).1] using d
  · intro x hx
    obtain ⟨q,rfl⟩ := hi x hx
    let w := historyChart (project q.mass)
    obtain ⟨h₁,h₂,h₃⟩ := hE w (rect _ hx).1 (rect _ hx).2
    refine ⟨h₁,h₂,fun he => ?_⟩
    have zvel : angularVelocity f w=0 := by
      by_contra h
      exact (h₃ h).ne he
    exact ⟨zvel,(angularVelocity_eq_zero_iff P hP ρ _ _ (chart_mem (pool_coordinates q).1).1.1).mp zvel⟩

/-- An interior planar solution lifts to the actual three-item history equation. -/
theorem history_of_planar_curve {P : Items → Items → ℝ} {hP : Admissible P} {ρ : Pool Items}
    {τ : ℝ} {γ : ℝ → Point} (inside : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ (4*τ) (γ t)) t) :
    IsDpoHistory P hP ρ τ (fun t => poolAt (γ t)) := by
  intro t ht
  let p := poolAt (γ t)
  let b := dpoResponse P hP ρ τ p
  have d := hd t
  rw [planar_flow_eq_dpo P hP ρ p τ (γ t) (inside t) (poolAt_mass (inside t))] at d
  have dx : HasDerivAt (fun s => (γ s).1) (b.mass 0-(γ t).1) t := d.fst
  have dy : HasDerivAt (fun s => (γ s).2) (b.mass 1-(γ t).2) t := d.snd
  have mass s := poolAt_mass (inside s)
  apply hasDerivAt_pi.mpr
  intro i
  change HasDerivAt (fun s => (poolAt (γ s)).mass i) (b.mass i-p.mass i) t
  simp only [mass,p]
  fin_cases i
  · exact dx
  · exact dy
  · have total := b.total
    rw [Fin.sum_univ_three] at total
    convert ((hasDerivAt_const t (1:ℝ)).sub dx).sub dy using 1
    change b.mass 2-(1-(γ t).1-(γ t).2) = 0-(b.mass 0-(γ t).1)-(b.mass 1-(γ t).2)
    linarith

/-- Convergence from every interior history initial condition excludes a
nonconstant periodic orbit in the population planar field. -/
theorem stationary_of_global_history {P : Items → Items → ℝ} {hP : Admissible P} {ρ z : Pool Items}
    {τ : ℝ} (attract : ∀ p, IsDpoHistory P hP ρ τ p → Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass))
    {γ : ℝ → Point} (inside : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ (4*τ) (γ t)) t)
    {T : ℝ} (hT : 0<T) (per : Function.Periodic γ T) :
    ∀ t, γ t = project z.mass := by
  have lim := project_continuous.continuousAt.tendsto.comp (attract _ (history_of_planar_curve inside hd))
  have eqn (t : ℝ) : project (poolAt (γ t)).mass = γ t := by
    rw [poolAt_mass (inside t)]
    rfl
  have limit : Tendsto γ atTop (𝓝 (project z.mass)) := lim.congr' (.of_forall eqn)
  intro t
  have nt : Tendsto (fun n : ℕ => t + (n:ℝ)*T) atTop atTop :=
    tendsto_atTop_add_const_left atTop t (tendsto_natCast_atTop_atTop.atTop_mul_const hT)
  have back (n : ℕ) : γ (t+(n:ℝ)*T)=γ t := by simpa only [nsmul_eq_mul] using (per.nsmul n) t
  exact tendsto_nhds_unique tendsto_const_nhds ((limit.comp nt).congr' (.of_forall back))

end PreferenceLearning.Planar
