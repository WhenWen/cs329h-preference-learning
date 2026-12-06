import Mathlib

namespace PreferenceLearning
open Set
open scoped ComplexConjugate

/-- Characteristic equation of a balanced reward/policy mode in the report's units. -/
def IsModeRoot (u ω : ℝ) (z : ℂ) : Prop :=
  (z + u) * (z + 1) = Complex.I * (u * ω : ℝ)

private theorem root_parts {u ω x y : ℝ} :
    IsModeRoot u ω ⟨x, y⟩ ↔
    y ^ 2 = (x + u) * (x + 1) ∧ y * (2 * x + u + 1) = u * ω := by
  simp [IsModeRoot, Complex.ext_iff, Complex.mul_re, Complex.mul_im, pow_two]
  constructor <;> rintro ⟨h, g⟩ <;> constructor <;> linarith

private def poly (u x : ℝ) := (x + u) * (x + 1) * (2*x + u + 1)^2

private theorem poly_strict {u : ℝ} (hu : 0 < u) : StrictMonoOn (poly u) (Ici 0) := by
  intro a ha b hb hab
  change 0 ≤ a at ha
  change 0 ≤ b at hb
  unfold poly
  gcongr

private theorem root_abscissa {u ω x : ℝ} (hu : 0 < u) (hx : 0 ≤ x) :
    (∃ y : ℝ, IsModeRoot u ω ⟨x, y⟩) ↔ poly u x = (u*ω)^2 := by
  have hd : 0 < 2*x + u + 1 := by linarith
  constructor
  · rintro ⟨y, hr⟩
    obtain ⟨hy, he⟩ := root_parts.mp hr
    unfold poly
    rw [← hy, ← mul_pow, he]
  · intro h
    refine ⟨u*ω/(2*x+u+1), root_parts.mpr ⟨?_, div_mul_cancel₀ _ hd.ne'⟩⟩
    rw [div_pow, div_eq_iff (pow_ne_zero _ hd.ne')]
    exact h.symm

private theorem poly_attains {u v : ℝ} (hu : 0 < u) (hv : poly u 0 ≤ v) :
    ∃ x ∈ Ici (0 : ℝ), poly u x = v := by
  have hv0 : 0 ≤ v := le_trans (by unfold poly; positivity) hv
  let b := v + 1
  have hb : 0 ≤ b := by dsimp [b]; linarith
  have h1 : 1 ≤ b + 1 := by linarith
  have h2 : 1 ≤ (2*b + u + 1)^2 := by nlinarith [sq_nonneg (2*b+u)]
  have h3 : v ≤ poly u b := calc
    v ≤ b + u := by dsimp [b]; linarith
    _ = (b+u)*1*1 := by ring
    _ ≤ poly u b := by unfold poly; gcongr
  obtain ⟨x, hx, he⟩ := intermediate_value_Icc hb (f := poly u)
    (by unfold poly; fun_prop) (show v ∈ Icc (poly u 0) (poly u b) from ⟨hv, h3⟩)
  exact ⟨x, hx.1, he⟩

private theorem threshold_cmp {u ω : ℝ} (hu : 0 < u) :
    (poly u 0 < (u*ω)^2 ↔ u + 2 + 1/u < ω^2) ∧
    (poly u 0 ≤ (u*ω)^2 ↔ u + 2 + 1/u ≤ ω^2) := by
  have he : poly u 0 = (u + 2 + 1/u) * u^2 := by
    unfold poly
    field_simp
    ring
  rw [he, mul_pow, mul_comm (u ^ 2)]
  exact ⟨mul_lt_mul_iff_left₀ (by positivity), mul_le_mul_iff_left₀ (by positivity)⟩

/-- A growing root exists exactly inside the instability window. -/
theorem growing_mode_iff {u ω : ℝ} (hu : 0 < u) :
    (∃ z, IsModeRoot u ω z ∧ 0 < z.re) ↔ u + 2 + 1/u < ω^2 := by
  rw [← (threshold_cmp (ω := ω) hu).1]
  constructor
  · rintro ⟨⟨x,y⟩, hr, hx⟩
    change 0 < x at hx
    rw [← (root_abscissa hu hx.le).mp ⟨y, hr⟩]
    exact poly_strict hu (Set.self_mem_Ici) hx.le hx
  · intro h
    obtain ⟨x, hx, he⟩ := poly_attains hu h.le
    obtain ⟨y, hy⟩ := (root_abscissa hu hx).mpr he
    refine ⟨⟨x,y⟩, hy, lt_of_le_of_ne hx ?_⟩
    rintro rfl
    exact h.ne he

/-- Below threshold every root lies strictly in the left half-plane. -/
theorem decaying_modes_iff {u ω : ℝ} (hu : 0 < u) :
    (∀ z, IsModeRoot u ω z → z.re < 0) ↔ ω^2 < u + 2 + 1/u := by
  rw [← not_le, ← (threshold_cmp (ω := ω) hu).2]
  constructor
  · intro hall h
    obtain ⟨x, hx, he⟩ := poly_attains hu h
    obtain ⟨y, hy⟩ := (root_abscissa hu hx).mpr he
    exact (not_lt_of_ge hx) (hall _ hy)
  · intro h ⟨x,y⟩ hr
    by_contra! hnonneg
    change 0 ≤ x at hnonneg
    apply h
    rw [← (root_abscissa hu hnonneg).mp ⟨y, hr⟩]
    exact (poly_strict hu).monotoneOn Set.self_mem_Ici hnonneg hnonneg

theorem neutral_mode_iff {u ω : ℝ} (hu : 0 < u) :
    (∃ y : ℝ, IsModeRoot u ω ⟨0,y⟩) ↔ ω^2 = u + 2 + 1/u := by
  rw [root_abscissa hu le_rfl]
  have h₁ := (threshold_cmp (ω := ω) hu).1
  have h₂ := (threshold_cmp (ω := ω) hu).2
  constructor
  · intro h
    exact le_antisymm (le_of_not_gt (fun hh => (h₁.mpr hh).ne h)) (h₂.mp h.le)
  · intro h
    exact le_antisymm (h₂.mpr h.ge) (le_of_not_gt (fun hh => (h₁.mp hh).ne h.symm))

theorem instability_window_nonempty {D : ℝ} (hD : 0 ≤ D) :
    (∃ u : ℝ, 0 < u ∧ u + 2 + 1/u < D^2) ↔ 2 < D := by
  constructor
  · rintro ⟨u, hu, h⟩
    have hb : 4 ≤ u + 2 + 1/u := by
      field_simp [hu]
      nlinarith [sq_nonneg (u-1)]
    nlinarith
  · intro h
    exact ⟨1, one_pos, by norm_num; nlinarith⟩

theorem damped_mode_threshold {η ω : ℝ} (hη : 0 < η) :
    (1-η)^2 + (η*ω)^2 < 1 ↔ η < 2/(1+ω^2) := by
  rw [lt_div_iff₀ (by positivity)]
  constructor
  · intro h
    by_contra! hneg
    nlinarith [mul_nonneg hη.le (sub_nonneg.mpr hneg)]
  · intro h
    nlinarith [mul_pos hη (sub_pos.mpr h)]

theorem small_gain_coercivity {a b ξ : ℝ} (hξ : 0 ≤ ξ) :
    (1-ξ)/2*(a^2+b^2) ≤ a^2+b^2-(1+ξ)*a*b := by
  nlinarith [mul_nonneg (show 0 ≤ 1+ξ by linarith) (sq_nonneg (a-b))]

end PreferenceLearning
