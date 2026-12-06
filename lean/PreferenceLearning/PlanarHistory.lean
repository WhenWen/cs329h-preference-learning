import PreferenceLearning.PlanarCirculation
import PreferenceLearning.DpoHistory

namespace PreferenceLearning.Planar

open Filter Set
open scoped Topology ContDiff Manifold

/-- Projection onto the two independent simplex coordinates. -/
def project (v : Items → ℝ) : Point := (v 0, v 1)

theorem project_continuous : Continuous project :=
  (continuous_apply 0).prodMk (continuous_apply 1)

theorem pool_coordinates (p : Pool Items) :
    project p.mass ∈ triangle ∧ masses (project p.mass) = p.mass := by
  have sum := p.total
  rw [Fin.sum_univ_three] at sum
  have hz : 1 - p.mass 0 - p.mass 1 = p.mass 2 := by linarith
  refine ⟨⟨p.positive 0,p.positive 1,?_⟩,?_⟩
  · simpa only [project,hz] using p.positive 2
  · funext i
    fin_cases i <;> simp [project,masses,hz]

/-- The sum of the first two masses and their conditional second-item share. -/
noncomputable def historyChart (p : Point) : Point := (p.1+p.2,p.2/(p.1+p.2))

theorem chart_mem {p : Point} (h : p ∈ triangle) :
    (historyChart p).1 ∈ Ioo 0 1 ∧ (historyChart p).2 ∈ Ioo 0 1 := by
  have hr := add_pos h.1 h.2.1
  refine ⟨⟨hr,?_⟩,div_pos h.2.1 hr,(div_lt_one hr).mpr ?_⟩
  · change p.1+p.2 < 1
    linarith [h.2.2]
  · linarith [h.1]

theorem polar_chart {p : Point} (h : p ∈ triangle) :
    polar (historyChart p).2 (historyChart p).1 = p := by
  have hr := (add_pos h.1 h.2.1).ne'
  ext <;> dsimp [historyChart,polar] <;> field_simp [hr]
  ring

theorem chart_continuous {p : Point} (h : p ∈ triangle) : ContinuousAt historyChart p := by
  exact (continuousAt_fst.add continuousAt_snd).prodMk
    (continuousAt_snd.div (continuousAt_fst.add continuousAt_snd) (add_pos h.1 h.2.1).ne')

theorem project_history_deriv {P : Items → Items → ℝ} {hP : Admissible P} {ρ : Pool Items}
    {τ : ℝ} {p : ℝ → Pool Items} (hp : IsDpoHistory P hP ρ τ p) {t : ℝ} (ht : 0 ≤ t) :
    HasDerivAt (fun s => project (p s).mass) (planarFlow P hP ρ (4*τ) (project (p t).mass)) t := by
  rw [planar_flow_eq_dpo P hP ρ (p t) τ _ (pool_coordinates _).1 (pool_coordinates _).2.symm]
  exact (hasDerivAt_pi.mp (hp t ht) 0).prodMk (hasDerivAt_pi.mp (hp t ht) 1)

theorem history_chart_deriv {P : Items → Items → ℝ} {hP : Admissible P} {ρ : Pool Items}
    {τ : ℝ} {p : ℝ → Pool Items} (hp : IsDpoHistory P hP ρ τ p) {t : ℝ} (ht : 0 ≤ t) :
    let x := project (p t).mass
    let f := planarFlow P hP ρ (4*τ) x
    let u := historyChart x
    HasDerivAt (fun s => historyChart (project (p s).mass))
      (f.1+f.2,(f.2-u.2*(f.1+f.2))/u.1) t := by
  intro x f u
  have d := project_history_deriv hp ht
  have dx : HasDerivAt (fun s => (project (p s).mass).1) f.1 t := d.fst
  have dy : HasDerivAt (fun s => (project (p s).mass).2) f.2 t := d.snd
  have dr : HasDerivAt (fun s => (historyChart (project (p s).mass)).1) (f.1+f.2) t := dx.add dy
  have hr := (chart_mem (pool_coordinates (p t)).1).1.1.ne'
  apply HasDerivAt.prodMk dr
  convert dy.div dr hr using 1
  change (f.2-x.2/(x.1+x.2)*(f.1+f.2))/(x.1+x.2) =
    (f.2*(x.1+x.2)-x.2*(f.1+f.2))/(x.1+x.2)^2
  field_simp [show x.1+x.2 ≠ 0 from hr]

/-- A compact family of interior pools fits strictly inside one radial and
angular coordinate rectangle. -/
theorem history_chart_rectangle {K : Set (Items → ℝ)} (hK : IsCompact K) (hne : K.Nonempty)
    (inside : ∀ x ∈ K, ∃ p : Pool Items, p.mass=x) :
    ∃ a b l u : ℝ, 0<a ∧ a<b ∧ b<1 ∧ 0<l ∧ l<u ∧ u<1 ∧
      ∀ x ∈ K, (historyChart (project x)).1 ∈ Ioo a b ∧ (historyChart (project x)).2 ∈ Ioo l u := by
  let C := fun x => historyChart (project x)
  have mem (x) (hx : x ∈ K) : (C x).1 ∈ Ioo 0 1 ∧ (C x).2 ∈ Ioo 0 1 := by
    obtain ⟨p,rfl⟩ := inside x hx
    exact chart_mem (pool_coordinates p).1
  have cc : ContinuousOn C K := by
    rintro x hx
    obtain ⟨p,rfl⟩ := inside x hx
    exact ((chart_continuous (pool_coordinates p).1).comp project_continuous.continuousAt).continuousWithinAt
  have bounds (g : (Items → ℝ) → ℝ) (hg : ContinuousOn g K) (hi : ∀ x ∈ K, g x ∈ Ioo 0 1) :
      ∃ a b : ℝ, 0<a ∧ a<b ∧ b<1 ∧ ∀ x ∈ K, g x ∈ Ioo a b := by
    obtain ⟨i,hiK,hmin⟩ := hK.exists_isMinOn hne hg
    obtain ⟨j,hjK,hmax⟩ := hK.exists_isMaxOn hne hg
    refine ⟨g i/2,(1+g j)/2,half_pos (hi i hiK).1,?_,?_,fun x hx => ⟨?_,?_⟩⟩
    · linarith [(hi i hiK).1,(hi j hjK).2,show g i ≤ g j from hmin hjK]
    · linarith [(hi j hjK).2]
    · linarith [(hi i hiK).1,show g i ≤ g x from hmin hx]
    · linarith [(hi j hjK).2,show g x ≤ g j from hmax hx]
  obtain ⟨a,b,ha,hab,hb,hr⟩ := bounds _ cc.fst (fun x hx => (mem x hx).1)
  obtain ⟨l,u,hl,hlu,hu,hc⟩ := bounds _ cc.snd (fun x hx => (mem x hx).2)
  exact ⟨a,b,l,u,ha,hab,hb,hl,hlu,hu,fun x hx => ⟨hr x hx,hc x hx⟩⟩

end PreferenceLearning.Planar
