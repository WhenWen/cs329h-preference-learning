import PreferenceLearning.Equilibrium
import PreferenceLearning.ScoreRange

namespace PreferenceLearning
open Finset Set
open scoped Classical

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def mix (p ν : Pool ι) (ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) : Pool ι where
  mass i := (1-ε)*p.mass i + ε*ν.mass i
  positive i := by
    rcases h₁.eq_or_lt with he|he
    · simp [he, ν.positive]
    · exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr he) (p.positive _))
        (mul_nonneg h₀ (ν.positive _).le)
  total := by simp [sum_add_distrib,← mul_sum,p.total,ν.total]

/-- DPO stationarity using the BT score equations and the exact regularized policy response. -/
def IsDpoFixed (P : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) (p μ : Pool ι) :=
  ∃ r, IsFit P μ r ∧ (response ρ τ r).mass = p.mass

private theorem anchored_fit {P : ι → ι → ℝ} (hP : Admissible P) (μ : Pool ι) (k : ι) :
    ∃! r : ι → ℝ, r k = 0 ∧ IsFit P μ r := by
  obtain ⟨s,⟨_,_,hf,_⟩,_⟩ := weighted_ranking P hP μ
  let r := fun i => s i - s k
  have h : IsFit P μ r := by simpa [IsFit,r,sub_sub_sub_cancel_right] using hf
  refine ⟨r, ⟨sub_self _,h⟩, fun y hy => ?_⟩
  obtain ⟨c,hc⟩ := fit_unique_mod_constant hy.2 h
  have hk := hc k
  simp [r,hy.1] at hk
  funext i
  simpa [← hk] using hc i

theorem uniform_fit_range (P : ι → ι → ℝ) (hP : Admissible P) :
    ∃ R : ℝ, 0 ≤ R ∧ ∀ (μ : Pool ι) (r : ι → ℝ), IsFit P μ r → ∀ i j, r i-r j ≤ R := by
  obtain ⟨k,_,hk⟩ := exists_min_image univ (fun a : ι × ι => P a.1 a.2) univ_nonempty
  have hl (i j) : P k.1 k.2 ≤ P i j := hk (i,j) (mem_univ _)
  let δ := P k.1 k.2
  let R := ((Fintype.card ι : ℝ)-1)/4 * Real.log ((1-δ)/δ)
  have hb (μ : Pool ι) (r) (hr : IsFit P μ r) (i j) : r i-r j ≤ R :=
    score_range hP hr (hP.pos _ _) hl i j
  let μ := softmax (fun _ : ι => 0)
  obtain ⟨r,⟨_,hf⟩,_⟩ := anchored_fit hP μ k.1
  exact ⟨R, by simpa using hb μ r hf k.1 k.1, hb⟩

private theorem continuous_of_compact_target {X Y : Type*} [TopologicalSpace X]
    [TopologicalSpace Y] [CompactSpace Y] (f : X → Y)
    (h : IsClosed {z : X × Y | f z.1 = z.2}) : Continuous f := by
  apply continuous_iff_isClosed.mpr
  intro s hs
  have he : f ⁻¹' s = Prod.fst '' ({z : X × Y | f z.1 = z.2} ∩ Prod.snd ⁻¹' s) := by
    ext x
    constructor
    · intro hx
      exact ⟨(x,f x),⟨rfl,hx⟩,rfl⟩
    · rintro ⟨⟨y,v⟩,⟨he,hv⟩,rfl⟩
      change f y ∈ s
      rw [show f y = v from he]
      exact hv
  rw [he]
  exact isClosedMap_fst_of_compactSpace _ (h.inter (hs.preimage continuous_snd))

theorem dpo_fixed_exists (P : ι → ι → ℝ) (hP : Admissible P) (ρ ν : Pool ι) (τ ε : ℝ)
    (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) : ∃ p : Pool ι, IsDpoFixed P ρ τ p (mix p ν ε h₀ h₁) := by
  classical
  obtain ⟨R,hR,hbox⟩ := uniform_fit_range P hP
  let k : ι := Classical.arbitrary ι
  let K := Set.Icc (fun _ : ι => -R) (fun _ => R)
  have hK : IsCompact K := isCompact_Icc
  letI : CompactSpace K := isCompact_iff_compactSpace.mp hK
  let μ := fun z : K => mix (response ρ τ z.val) ν ε h₀ h₁
  have cm (i) : Continuous (fun z : K => (μ z).mass i) := by
    let e := fun (j : ι) (z : K) => Real.exp (Real.log (ρ.mass j) + z.val j / τ)
    have ce (j) : Continuous (e j) :=
      (continuous_const.add (((continuous_apply j).comp continuous_subtype_val).div_const _)).rexp
    change Continuous (fun z => (1-ε)*(e i z / ∑ j, e j z)+ ε*ν.mass i)
    exact (continuous_const.mul ((ce i).div (continuous_finset_sum _ (fun j _ => ce j))
      (fun z => (sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty).ne'))).add continuous_const
  let u := fun z : K => (anchored_fit hP (μ z) k).choose
  have hu (z : K) : (u z) k = 0 ∧ IsFit P (μ z) (u z) := (anchored_fit hP (μ z) k).choose_spec.1
  have ub (z) : u z ∈ K := by
    constructor
    · intro i
      have h := hbox _ _ (hu z).2 k i
      rw [(hu z).1] at h
      linarith
    · intro i
      simpa [(hu z).1] using hbox _ _ (hu z).2 i k
  let f := fun z : K => (⟨u z,ub z⟩ : K)
  have graph : {z : K × K | f z.1 = z.2} =
      {z | z.2.val k = 0} ∩ ⋂ i, {z | ∑ j, (μ z.1).mass j * link (z.2.val i-z.2.val j)
        = win P (μ z.1) i} := by
    ext ⟨x,y⟩
    simp only [mem_setOf_eq,mem_inter_iff,mem_iInter]
    constructor
    · rintro rfl
      exact hu x
    · intro hy
      apply Subtype.ext
      exact ((anchored_fit hP (μ x) k).choose_spec.2 y.val hy).symm
  have cf : Continuous f := by
    apply continuous_of_compact_target f
    rw [graph]
    have ev (i : ι) : Continuous (fun x : K × K => x.2.val i) :=
      (continuous_apply i).comp (continuous_subtype_val.comp continuous_snd)
    apply IsClosed.inter (isClosed_eq (ev k) continuous_const)
    apply isClosed_iInter
    intro i
    apply isClosed_eq
    · apply continuous_finset_sum
      intro j _
      have cl : Continuous link := by
        unfold link
        apply Continuous.inv₀
        · fun_prop
        · intro x
          positivity
      exact ((cm j).comp continuous_fst).mul (cl.comp ((ev i).sub (ev j)))
    · unfold win
      apply continuous_finset_sum
      intro j _
      exact ((cm j).comp continuous_fst).mul continuous_const
  have hne : K.Nonempty := ⟨0,fun _ => by simpa using hR,fun _ => hR⟩
  obtain ⟨z,hz⟩ := brouwer_fixed_point K (convex_Icc _ _) hK hne ⟨f,cf⟩
  refine ⟨response ρ τ z.val,z.val,?_,rfl⟩
  have he : u z = z.val := congrArg Subtype.val hz
  have hh := (hu z).2
  rw [he] at hh
  exact hh

end PreferenceLearning
