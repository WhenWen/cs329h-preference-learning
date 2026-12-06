import PreferenceLearning.HistoryAttraction

namespace PreferenceLearning

open Filter Set Metric
open scoped Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The invariance principle for a confined DPO history. Every omega-limit
point starts a complete forward trajectory on which the energy is constant. -/
theorem dpo_history_lasalle {P : ι → ι → ℝ} {hP : Admissible P}
    {ρ z : Pool ι} {τ : ℝ} (hτ : 0 < τ)
    (p : ℝ → Pool ι) (hp : IsDpoHistory P hP ρ τ p)
    {K : Set (ι → ℝ)} (hc : IsCompact K) (hi : ∀ x ∈ K, ∃ q : Pool ι, q.mass = x)
    (stay : ∀ t ≥ 0, (p t).mass ∈ K)
    (E : (ι → ℝ) → ℝ) (hE : ContinuousOn E K)
    (dec : AntitoneOn (fun t => E (p t).mass) (Ici 0))
    (inv : ∀ q : ℝ → Pool ι, IsDpoHistory P hP ρ τ q →
      (∀ t ≥ 0, (q t).mass ∈ K) → (∀ t ≥ 0, E (q t).mass = E (q 0).mass) → q 0 = z) :
    Tendsto (fun t => (p t).mass) atTop (𝓝 z.mass) := by
  let e := fun t : ℝ => E (p (max t 0)).mass
  have mono : Antitone e := fun s t h => dec (show 0 ≤ max s 0 from le_max_right ..) (show 0 ≤ max t 0 from le_max_right ..) (max_le_max_right 0 h)
  have bdd : BddBelow (range e) := (hc.image_of_continuousOn hE).bddBelow.mono (by
    rintro _ ⟨t,rfl⟩
    exact ⟨_,stay _ (le_max_right ..),rfl⟩)
  let l := ⨅ t, e t
  have elim : Tendsto (fun t => E (p t).mass) atTop (𝓝 l) :=
    (tendsto_atTop_ciInf mono bdd).congr' (by
      filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht
      simp only [e,max_eq_left ht])
  apply hc.tendsto_nhds_of_unique_mapClusterPt (by
    filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht using stay t ht)
  intro x hx hclus
  obtain ⟨q,hq⟩ := hi x hx
  obtain ⟨γ,h0,hγ⟩ := (dpo_history_existence_confinement P hP ρ q hτ).1
  obtain ⟨s,hxlim,hs⟩ := hclus.exists_seq_tendsto
  obtain ⟨k,_,cmp⟩ := dpo_history_restart_bound hP ρ hτ
  have shifted (t : ℝ) (ht : 0 ≤ t) :
      Tendsto (fun i => (p (s i+t)).mass) atTop (𝓝 (γ t).mass) := by
    apply tendsto_iff_dist_tendsto_zero.mpr
    have initial : Tendsto (fun i => dist (p (s i)).mass x) atTop (𝓝 0) :=
      tendsto_iff_dist_tendsto_zero.mp hxlim
    have upper := initial.mul_const (Real.exp (k*t))
    rw [zero_mul] at upper
    apply squeeze_zero' (Eventually.of_forall fun _ => dist_nonneg) _ upper
    filter_upwards [hs.eventually_ge_atTop 0] with i hs0
    simpa only [dist_eq_norm,h0,hq] using cmp p γ hp hγ (s i) hs0 t ht
  have inside t (ht : 0 ≤ t) : (γ t).mass ∈ K := hc.isClosed.mem_of_tendsto (shifted t ht) (by
    filter_upwards [hs.eventually_ge_atTop 0] with i h using stay _ (add_nonneg h ht))
  have eqE t (ht : 0 ≤ t) : E (γ t).mass = l := by
    have hav := (hE _ (inside t ht)).tendsto.comp (tendsto_nhdsWithin_iff.mpr ⟨shifted t ht,by
      filter_upwards [hs.eventually_ge_atTop 0] with i h using stay _ (add_nonneg h ht)⟩)
    exact tendsto_nhds_unique hav (elim.comp (tendsto_atTop_add_const_right atTop t hs))
  have heq := inv γ hγ inside (fun t ht => (eqE t ht).trans (eqE 0 le_rfl).symm)
  rw [h0] at heq
  exact hq.symm.trans (congrArg Pool.mass heq)

end PreferenceLearning
