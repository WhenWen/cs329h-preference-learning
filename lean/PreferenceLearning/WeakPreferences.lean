import PreferenceLearning.Exploitability

namespace PreferenceLearning
open Finset Set

private theorem link_derivative (x : ℝ) :
    HasDerivAt link (1-4*(link x-1/2)^2) x := by
  have hd := (((hasDerivAt_id x).const_mul 4).neg.exp.const_add 1).inv
    (by positivity : 1+Real.exp (-(4*x)) ≠ 0)
  convert hd using 1
  unfold link
  simp only [Pi.neg_apply,id_eq, mul_one]
  field_simp
  ring

private theorem link_zero : link 0 = 1/2 := by norm_num [link]

private theorem link_linear_pos {x : ℝ} (hx : 0 ≤ x) : 0 ≤ link x-1/2 ∧ link x-1/2 ≤ x := by
  have lo := link_strictMono.monotone hx
  rw [link_zero] at lo
  refine ⟨by linarith,?_⟩
  rcases hx.eq_or_lt with rfl|h
  · rw [link_zero]; linarith
  obtain ⟨y,_,hy⟩ := exists_hasDerivAt_eq_slope link _ h
    (fun z _ => (link_derivative z).continuousAt.continuousWithinAt) (fun z _ => link_derivative z)
  rw [link_zero,sub_zero,eq_div_iff h.ne'] at hy
  nlinarith [mul_nonneg (sq_nonneg (link y-1/2)) h.le]

/-- The normalized logistic link agrees with its linearization up to a uniform cubic error. -/
theorem link_cubic (x : ℝ) : |link x-1/2-x| ≤ 4*|x|^3 := by
  have pos (a : ℝ) (ha : 0 ≤ a) : |link a-1/2-a| ≤ 4*a^3 := by
    rcases ha.eq_or_lt with rfl|h
    · norm_num [link_zero]
    have hd z : HasDerivAt (fun w => link w-1/2-w) (-4*(link z-1/2)^2) z := by
      convert ((link_derivative z).sub_const (1/2)).sub (hasDerivAt_id z) using 1
      ring
    obtain ⟨z,hz,he⟩ := exists_hasDerivAt_eq_slope _ _ h
      (fun y _ => (hd y).continuousAt.continuousWithinAt) (fun y _ => hd y)
    simp only [link_zero,sub_self,sub_zero,eq_div_iff h.ne'] at he
    rw [← he,abs_mul,abs_of_nonneg h.le,abs_of_nonpos (by nlinarith [sq_nonneg (link z-1/2)] : -4*(link z-1/2)^2 ≤ 0)]
    have hlin := link_linear_pos hz.1.le
    have hs := pow_le_pow_left₀ hlin.1 (hlin.2.trans hz.2.le) 2
    nlinarith [mul_le_mul_of_nonneg_right hs h.le]
  rcases le_total 0 x with h|h
  · simpa [abs_of_nonneg h] using pos x h
  · have he : link (-x)-1/2-(-x) = -(link x-1/2-x) := by rw [link_neg]; ring
    rw [abs_of_nonpos h]
    have hn := pos (-x) (neg_nonneg.mpr h)
    rwa [he,abs_neg] at hn

variable {ι : Type*} [Fintype ι] [Nonempty ι]

private theorem log_coercive {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (ha' : a ≤ 1) (hb' : b ≤ 1) :
    (a-b)^2 ≤ (a-b)*(Real.log a-Real.log b) := by
  have inc (u v : ℝ) (hu : 0 < u) (hv : v ≤ 1) (h : u < v) :
      v-u ≤ Real.log v-Real.log u := by
    obtain ⟨w,hw,he⟩ := exists_hasDerivAt_eq_slope Real.log _ h
      (fun z hz => (Real.continuousAt_log (hu.trans_le hz.1).ne').continuousWithinAt)
      (fun z hz => Real.hasDerivAt_log (hu.trans hz.1).ne')
    have hinv : 1 ≤ w⁻¹ := (one_le_inv₀ (hu.trans hw.1)).mpr (hw.2.le.trans hv)
    rw [eq_div_iff (sub_pos.mpr h).ne'] at he
    nlinarith [mul_le_mul_of_nonneg_right hinv (sub_nonneg.mpr h.le)]
  rcases lt_trichotomy a b with h|rfl|h
  · nlinarith [mul_le_mul_of_nonneg_left (inc a b ha hb' h) (sub_nonneg.mpr h.le)]
  · simp
  · nlinarith [mul_le_mul_of_nonneg_left (inc b a hb ha' h) (sub_nonneg.mpr h.le)]


/-- A uniform score residual bounds the distance to the regularized game equilibrium.
A common additive error in the scores cancels. -/
theorem fixed_point_score_error (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j)
    (ρ p q : Pool ι) {τ : ℝ} (hτ : 0 < τ) (r : ι → ℝ)
    (hp : (response ρ τ r).mass = p.mass)
    (hq : (response ρ τ (action A q.mass)).mass = q.mass)
    (m E : ℝ) (he : ∀ i, |r i-m-action A p.mass i| ≤ E) :
    ∑ i, |p.mass i-q.mass i| ≤ Fintype.card ι * E / τ := by
  let d := fun i => p.mass i-q.mass i
  let err := fun i => r i-m-action A p.mass i
  have dz : ∑ i, d i = 0 := by simp [d,sum_sub_distrib,p.total,q.total]
  obtain ⟨a,ha⟩ := response_log ρ τ r
  obtain ⟨b,hb⟩ := response_log ρ τ (action A q.mass)
  rw [hp] at ha
  rw [hq] at hb
  have lin i : action A d i = action A p.mass i - action A q.mass i := by
    simp [d,action,mul_sub,sum_sub_distrib]
  have iden i : τ*(d i*(Real.log (p.mass i)-Real.log (q.mass i))) =
      d i*err i + d i*action A d i + (m-τ*(a-b))*d i := by
    rw [ha,hb,lin]
    dsimp only [err]
    field_simp
    ring
  have ident := sum_congr (s₁ := univ) rfl (fun i _ => iden i)
  simp only [sum_add_distrib,← mul_sum,dz,mul_zero,skew_quadratic A hA,add_zero] at ident
  have le1 (v : Pool ι) (i) : v.mass i ≤ 1 := by
    rw [← v.total]
    exact single_le_sum (fun j _ => (v.positive j).le) (mem_univ _)
  have lower := sum_le_sum (s := univ) (fun i _ => log_coercive (p.positive i) (q.positive i) (le1 p i) (le1 q i))
  have upper : ∑ i, d i*err i ≤ (∑ i, |d i|)*E := by
    rw [sum_mul]
    apply sum_le_sum
    intro i _
    calc
      d i*err i ≤ |d i*err i| := le_abs_self _
      _ = |d i| * |err i| := abs_mul _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left (he i) (abs_nonneg _)
  have est : τ*(∑ i, (d i)^2) ≤ (∑ i, |d i|)*E :=
    (mul_le_mul_of_nonneg_left lower hτ.le).trans (ident.trans_le upper)
  have cs : (∑ i, |d i|)^2 ≤ (Fintype.card ι:ℝ)*∑ i, (d i)^2 := by
    simpa only [sq_abs,card_univ] using (sq_sum_le_card_mul_sum_sq (s := univ) (f := fun i => |d i|))
  apply (le_div_iff₀ hτ).mpr
  change (∑ i, |d i|)*τ ≤ _
  by_cases h : ∑ i, |d i| = 0
  · rw [h,zero_mul]
    exact mul_nonneg (Nat.cast_nonneg _) ((abs_nonneg _).trans (he (Classical.arbitrary ι)))
  have hp' : 0 < ∑ i, |d i| := lt_of_le_of_ne (sum_nonneg fun _ _ => abs_nonneg _) (Ne.symm h)
  apply le_of_mul_le_mul_left (a := ∑ i, |d i|) _ hp'
  nlinarith [mul_le_mul_of_nonneg_left cs hτ.le,
    mul_le_mul_of_nonneg_left est (Nat.cast_nonneg (α := ℝ) (Fintype.card ι))]


private theorem weak_range {c : ℝ} (hc : 0 ≤ c) (hc' : c ≤ 1/2) {P : ι → ι → ℝ}
    (hP : Admissible P) (hl : ∀ i j, (1-c)/2 ≤ P i j) {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) (i j : ι) : |r i-r j| ≤ (Fintype.card ι:ℝ)*c := by
  let δ := (1-c)/2
  have hδ : 0 < δ := by dsimp [δ]; linarith
  have hu : 0 < 1-δ := by dsimp [δ]; linarith
  have bound := Real.log_le_sub_one_of_pos (div_pos hu hδ)
  have ratio : (1-δ)/δ ≤ 1+4*c := by
    apply (div_le_iff₀ hδ).mpr
    dsimp [δ]
    nlinarith [mul_nonneg hc (sub_nonneg.mpr hc')]
  have logb : Real.log ((1-δ)/δ) ≤ 4*c := by linarith
  have hn : (1:ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos (α := ι)
  have ub a b := (score_range hP hr hδ hl a b).trans
    (mul_le_mul_of_nonneg_left logb (by linarith))
  exact abs_le.mpr ⟨by linarith [ub j i],by linarith [ub i j]⟩

/-- At calibrated weak preferences the on-policy DPO target is within a cubic ℓ¹
distance of the unique on-policy IPO target. The constant is independent of the reference. -/
theorem weak_preference_comparison (B : ι → ι → ℝ) (hB : ∀ i j, B j i = -B i j)
    (hb : ∀ i j, |B i j| ≤ 1/2) (ρ : Pool ι) {τ c : ℝ} (hτ : 0 < τ)
    (hc : 0 ≤ c) (hc' : c ≤ 1/2) :
    let P := fun i j => 1/2+c*B i j
    let A := fun i j => c*B i j
    ∃ p q : Pool ι, IsDpoFixed P ρ τ p p ∧ (response ρ τ (action A q.mass)).mass = q.mass ∧
      (∀ p', IsDpoFixed P ρ τ p' p' → p' = p) ∧
      (∀ q', (response ρ τ (action A q'.mass)).mass = q'.mass → q' = q) ∧
      ∑ i, |p.mass i-q.mass i| ≤ (4*(Fintype.card ι:ℝ)^4/τ)*c^3 := by
  intro P A
  have bounds i j : (1-c)/2 ≤ P i j ∧ P i j ≤ (1+c)/2 := by
    obtain ⟨lo,hi⟩ := abs_le.mp (hb i j)
    dsimp [P]
    constructor <;> nlinarith [mul_le_mul_of_nonneg_left lo hc,mul_le_mul_of_nonneg_left hi hc]
  have sk i j : A j i = -A i j := by dsimp [A]; rw [hB]; ring
  have hP : Admissible P := ⟨fun i j => by linarith [(bounds i j).1],
    fun i j => by linarith [(bounds i j).2],fun i j => by dsimp [P]; rw [hB i j]; ring⟩
  obtain ⟨p,hp,up⟩ := dpo_on_policy_target P hP ρ hτ
  obtain ⟨q,hq,uq⟩ := ipo_fixed_point ρ ρ hτ 0 A sk
  simp only [ipoScore,sub_zero,one_mul,zero_mul,add_zero] at hq uq
  refine ⟨p,q,hp,hq,up,uq,?_⟩
  obtain ⟨r,hr,hresp⟩ := hp
  let m := ∑ j, p.mass j*r j
  let D := (Fintype.card ι:ℝ)*c
  let rem := fun i j => link (r i-r j)-1/2-(r i-r j)
  have hrange i j : |r i-r j| ≤ D := weak_range hc hc' hP (fun i j => (bounds i j).1) hr i j
  have re i j : |rem i j| ≤ 4*D^3 := (link_cubic _).trans
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (hrange i j) 3) (by norm_num))
  have err i : |r i-m-action A p.mass i| ≤ 4*D^3 := by
    have eqn : ∑ j, p.mass j*rem i j = -(r i-m-action A p.mass i) := by
      have fit := hr i
      change (∑ j, p.mass j*link (r i-r j)) = ∑ j, p.mass j*(1/2+A i j) at fit
      simp only [mul_add,sum_add_distrib,← sum_mul,p.total,one_mul] at fit
      simp only [rem,mul_sub,sum_sub_distrib,← sum_mul,p.total,one_mul,fit,m,action]
      simp_rw [mul_comm (p.mass _) (A _ _)]
      ring
    rw [← abs_neg,← eqn]
    calc
      _ ≤ ∑ j, |p.mass j * rem i j| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, p.mass j*(4*D^3) := sum_le_sum fun j _ => by
        rw [abs_mul,abs_of_pos (p.positive j)]
        exact mul_le_mul_of_nonneg_left (re i j) (p.positive j).le
      _ = _ := by rw [← sum_mul,p.total,one_mul]
  convert fixed_point_score_error A sk ρ p q hτ r hresp hq m _ err using 1
  dsimp [D]
  ring

end PreferenceLearning
