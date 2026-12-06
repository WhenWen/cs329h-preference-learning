import Mathlib.Analysis.Calculus.DerivativeTest
import Mathlib.Topology.Maps.Proper.Basic
import Mathlib.Topology.Order.IntermediateValue

namespace PreferenceLearning.Planar
open Set Filter

/-- Select continuously the zero of a strictly increasing scalar field on a
compact radial interval, using its nearest endpoint if the zero is outside.
An interior point with nonzero signal is strictly on the corresponding side
of the selected value. -/
theorem continuous_clamped_zero {a b : ℝ} (hab : a < b) (H : ℝ → ℝ → ℝ)
    (hc : Continuous (fun p : ℝ × Icc a b => H p.1 p.2))
    (hm : ∀ s, StrictMonoOn (H s) (Icc a b)) :
    ∃ R : ℝ → Icc a b, Continuous R ∧
      ∀ s r, r ∈ Ioo a b →
        (0 < H s r → (R s : ℝ) < r) ∧ (H s r < 0 → r < (R s : ℝ)) := by
  let J := Icc a b
  let lo : J := ⟨a,left_mem_Icc.mpr hab.le⟩
  let hi : J := ⟨b,right_mem_Icc.mpr hab.le⟩
  let v := fun s => max (H s a) (min 0 (H s b))
  have eval (q : J) : Continuous (fun s => H s q) :=
    hc.comp (show Continuous (fun s : ℝ => (s,q)) from continuous_id.prodMk continuous_const)
  have cv : Continuous v := (eval lo).max (continuous_const.min (eval hi))
  have existsRoot s : ∃ q : J, H s q = v s := by
    have hI : ContinuousOn (H s) J := continuousOn_iff_continuous_restrict.mpr
      (hc.comp (show Continuous (fun q : J => (s,q)) from continuous_const.prodMk continuous_id))
    have root := intermediate_value_Icc hab.le hI
    have ends : H s a ≤ H s b := ((hm s) lo.property hi.property hab).le
    obtain ⟨r,hr,eq⟩ := root (show v s ∈ Icc (H s a) (H s b) from
      ⟨le_max_left ..,max_le ends (min_le_right ..)⟩)
    exact ⟨⟨r,hr⟩,eq⟩
  choose R hR using existsRoot
  refine ⟨R,?_,?_⟩
  · apply continuous_iff_isClosed.mpr
    intro C hC
    let G : Set (ℝ × Icc a b) := {p | H p.1 p.2 = v p.1}
    have hG : IsClosed G := isClosed_eq hc (cv.comp continuous_fst)
    have eq : R ⁻¹' C = Prod.fst '' (G ∩ (Prod.snd ⁻¹' C)) := by
      ext s
      constructor
      · intro hs
        exact ⟨(s,R s),⟨hR s,hs⟩,rfl⟩
      · rintro ⟨⟨s',q⟩,⟨he,hq⟩,rfl⟩
        have eq : (q:ℝ) = R s' := (hm s').injOn q.property (R s').property (he.trans (hR s').symm)
        exact (Subtype.ext eq : q=R s') ▸ hq
    exact eq ▸ isClosedMap_fst_of_compactSpace _ (hG.inter (hC.preimage continuous_snd))
  · intro s r hr
    have hl := hm s lo.property (Ioo_subset_Icc_self hr) hr.1
    have hh := hm s (Ioo_subset_Icc_self hr) hi.property hr.2
    constructor
    · intro h
      by_contra! bad
      have hy := (hm s).monotoneOn (Ioo_subset_Icc_self hr) (R s).property bad
      rw [hR] at hy
      exact (not_lt_of_ge hy) (max_lt (by exact hl) ((min_le_left ..).trans_lt h))
    · intro h
      by_contra! bad
      have hy := (hm s).monotoneOn (R s).property (Ioo_subset_Icc_self hr) bad
      rw [hR] at hy
      exact (not_lt_of_ge hy) ((lt_min h (by exact hh)).trans_le (le_max_right ..))

end PreferenceLearning.Planar
