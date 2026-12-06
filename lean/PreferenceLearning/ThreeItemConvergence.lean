import PreferenceLearning.ThreeItemHistory
import PreferenceLearning.PlanarEnergy

namespace PreferenceLearning.Planar

open Set Filter Finset
open scoped Topology

/-- Global convergence in the logarithmic clock for arbitrary three-item
preferences, temperature, and reference. -/
theorem three_item_history_convergence {P : Items → Items → ℝ} (hP : Admissible P)
    (ρ z : Pool Items) {τ : ℝ} (hτ : 0<τ) (hz : IsDpoFixed P ρ τ z z)
    {p : ℝ → Pool Items} (hp : IsDpoHistory P hP ρ τ p) :
    Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) ∧
    Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  suffices pool : Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) from
    ⟨pool,dpo_policy_of_pool_limit hP ρ hz pool⟩
  by_cases bt : (∑ i,logOdds (cyclicProb P i))=0
  · obtain ⟨r,hr⟩ := (exact_iff_logOdds P hP).mpr bt
    have h := bradley_terry_history P hP ρ r hr hτ
    have eqn := dpo_on_policy_unique hP hτ h.2.1 hz
    rw [← eqn]
    exact (h.2.2.2 p hp).2.1
  · apply three_item_limit_of_rectangular_energy hτ hz bt _ hp
    intro a b l u ha hab hb hl hlu hu
    obtain ⟨E,smooth,dec⟩ := exists_rectangular_lyapunov P hP ρ
      (mul_pos (by norm_num : (0:ℝ)<4) hτ) bt ha hab hb hl hu
    exact ⟨E,fun w hr hc => ⟨smooth.differentiable (by simp) w,dec w hr hc⟩⟩

/-- Main-paper three-item theorem in physical time: the unique equilibrium
attracts both the running pool and the instantaneous policy from every
full-support start. -/
theorem three_item_dpo_global (P : Items → Items → ℝ) (hP : Admissible P)
    (ρ : Pool Items) {τ : ℝ} (hτ : 0<τ) :
    ∃ z : Pool Items, IsDpoFixed P ρ τ z z ∧ (∀ q, IsDpoFixed P ρ τ q q → q=z) ∧
      (∀ p₀ : Pool Items, ∃ p, p 0=p₀ ∧ IsPhysicalDpoHistory P hP ρ τ p) ∧
      ∀ p, IsPhysicalDpoHistory P hP ρ τ p →
        Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) ∧
        Tendsto (fun t => (dpoResponse P hP ρ τ (p t)).mass) atTop (𝓝 z.mass) := by
  obtain ⟨z,hz,unique⟩ := dpo_on_policy_target P hP ρ hτ
  have transfer p₀ := physical_dpo_global hP ρ p₀ z hτ hz (fun _ hp =>
    (three_item_history_convergence hP ρ z hτ hz hp).1)
  exact ⟨z,hz,unique,fun p₀ => (transfer p₀).1,(transfer z).2⟩

/-- Every periodic interior solution of the three-item planar field is
stationary, including solutions in the exact Bradley–Terry case. -/
theorem three_item_no_nonconstant_periodic {P : Items → Items → ℝ} (hP : Admissible P)
    (ρ : Pool Items) {β : ℝ} (hβ : 0<β) {γ : ℝ → Point} (inside : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t)
    {T : ℝ} (hT : 0<T) (per : Function.Periodic γ T) : ∀ t, γ t = γ 0 := by
  have hτ : 0<β/4 := by positivity
  obtain ⟨z,hz,_⟩ := dpo_on_policy_target P hP ρ hτ
  have eqn := stationary_of_global_history (fun _ h =>
    (three_item_history_convergence hP ρ z hτ hz h).1) inside
    (by simpa only [show 4*(β/4)=β by ring] using hd) hT per
  exact fun t => (eqn t).trans (eqn 0).symm

end PreferenceLearning.Planar
