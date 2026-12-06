import PreferenceLearning.RewardConvergence

namespace PreferenceLearning
open Set Metric Filter Finset
open scoped Topology

/-- A nonlinear weak-feedback estimate for the coupled centered reward and
policy equations. The spectral lower bound for the reward derivative and the
upper bound for the logit derivative only need to hold on admissible directions. -/
theorem weak_feedback_decay {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (G : E × E → E) (hG : DifferentiableAt ℝ G 0) (h0 : G 0=0) (D : Set E)
    {α τ h κ : ℝ} (hα : 0 < α) (hτ : 0 < τ) (hh : 0 < h) (hκ : 0 ≤ κ) (gain : κ < τ*h)
    (pos : ∀ v ∈ D, h*‖v‖^2 ≤ inner ℝ v (fderiv ℝ G 0 (v,0)))
    (feedback : ∀ y ∈ D, ‖fderiv ℝ G 0 (0,y)‖ ≤ κ*‖y‖) :
    let weight := α*τ^2*h
    let V := fun z : E × E => ‖z.1‖^2+weight*‖z.2‖^2
    ∃ δ > 0, ∃ rate > 0, ∀ z : ℝ → E × E,
      (∀ t ≥ 0, (z t).1 ∈ D ∧ (z t).2 ∈ D) →
      (∀ t ≥ 0, HasDerivAt z ((-α) • G (z t),τ⁻¹ • (z t).1-(z t).2) t) →
      V (z 0) < δ → ∀ t ≥ 0, V (z t) ≤ Real.exp (-rate*t)*V (z 0) := by
  intro weight V
  let J := fderiv ℝ G 0
  let gap := h-κ/τ
  have gapPos : 0 < gap := sub_pos.mpr ((div_lt_iff₀ hτ).mpr (by linarith))
  let m := min 1 (τ^2)
  have hm : 0 < m := lt_min one_pos (sq_pos_of_pos hτ)
  let ε := gap*m/8
  have hε : 0 < ε := by dsimp [ε]; positivity
  have small := hG.hasFDerivAt.isLittleO.bound hε
  obtain ⟨R,hR,hr⟩ := Metric.eventually_nhds_iff.mp small
  have hw : 0 < weight := by dsimp [weight]; positivity
  let C := max 1 weight
  have hC : 0 < C := lt_max_of_lt_left one_pos
  let rate := α*gap*m/(2*C)
  have hrate : 0 < rate := by dsimp [rate]; positivity
  let δ := min 1 weight * (R/2)^2
  have hδ : 0 < δ := mul_pos (lt_min one_pos hw) (sq_pos_of_pos (half_pos hR))
  have close (z : E × E) (hz : V z ≤ δ) : ‖z‖ < R := by
    have lo : 0 < min 1 weight := lt_min one_pos hw
    have first : min 1 weight * ‖z.1‖^2 ≤ V z := by
      dsimp [V]; nlinarith [mul_le_mul_of_nonneg_right (min_le_left 1 weight) (sq_nonneg ‖z.1‖),
        mul_nonneg hw.le (sq_nonneg ‖z.2‖)]
    have second : min 1 weight * ‖z.2‖^2 ≤ V z := by
      dsimp [V]; nlinarith [mul_le_mul_of_nonneg_right (min_le_right 1 weight) (sq_nonneg ‖z.2‖),sq_nonneg ‖z.1‖]
    have a := le_of_mul_le_mul_left (first.trans hz) lo
    have b := le_of_mul_le_mul_left (second.trans hz) lo
    change ‖z.1‖^2 ≤ (R/2)^2 at a
    change ‖z.2‖^2 ≤ (R/2)^2 at b
    exact max_lt (by nlinarith [norm_nonneg z.1]) (by nlinarith [norm_nonneg z.2])
  let V' := fun z : E × E => 2*inner ℝ z.1 ((-α) • G z)+weight*(2*inner ℝ z.2 (τ⁻¹ • z.1-z.2))
  have derivBound (z : E × E) (hv : z.1 ∈ D) (hy : z.2 ∈ D) (hz : V z ≤ δ) :
      V' z ≤ -rate*V z := by
    let a := ‖z.1‖
    let b := ‖z.2‖
    let e := G z-J z
    have rem : ‖e‖ ≤ ε*‖z‖ := by simpa [e,J,h0] using hr (by simpa using close z hz)
    have err : inner ℝ z.1 e ≥ -(ε*(a^2+b^2)) := by
      have ab : a*‖z‖ ≤ a^2+b^2 := by
        change a*max a b ≤ _
        rcases le_total a b with hab|hab
        · rw [max_eq_right hab]; nlinarith [sq_nonneg (a-b),sq_nonneg a,sq_nonneg b]
        · rw [max_eq_left hab]; nlinarith [sq_nonneg b]
      have h := neg_le_of_abs_le ((abs_real_inner_le_norm z.1 e).trans
        (mul_le_mul_of_nonneg_left rem (norm_nonneg _)))
      nlinarith only [h,mul_le_mul_of_nonneg_left ab hε.le]
    have split : G z = J (z.1,0)+J (0,z.2)+e := by
      rw [← map_add]; change G z=J (z.1+0,0+z.2)+e; simp [e]
    have cross := neg_le_of_abs_le ((abs_real_inner_le_norm z.1 (J (0,z.2))).trans
      (mul_le_mul_of_nonneg_left (feedback _ hy) (norm_nonneg z.1)))
    have cross₂ := real_inner_le_norm z.2 z.1
    have lower := pos _ hv
    change h*a^2 ≤ _ at lower
    change -(a*(κ*b)) ≤ _ at cross
    change _ ≤ b*a at cross₂
    have grad : h*a^2-κ*a*b-ε*(a^2+b^2) ≤ inner ℝ z.1 (G z) := by
      rw [split,inner_add_right,inner_add_right]; linarith only [lower,cross,err]
    have epsEq : 2*ε=gap*m/4 := by dsimp [ε]; ring
    have kEq : κ=τ*(h-gap) := by dsimp [gap]; field_simp; ring
    have mixBound : 2*h*a^2+2*h*(τ*b)^2-2*(κ+h*τ)*a*b ≥ gap*(a^2+(τ*b)^2) := by
      have c : 0 ≤ 2*h-gap := by dsimp [gap]; linarith [div_nonneg hκ hτ.le]
      rw [kEq]; nlinarith only [mul_nonneg c (sq_nonneg (a-τ*b))]
    have mBd : m*(a^2+b^2) ≤ a^2+(τ*b)^2 := by
      nlinarith only [mul_le_mul_of_nonneg_right (min_le_left 1 (τ^2)) (sq_nonneg a),
        mul_le_mul_of_nonneg_right (min_le_right 1 (τ^2)) (sq_nonneg b)]
    have cBd : V z ≤ C*(a^2+b^2) := by
      change a^2+weight*b^2 ≤ C*(a^2+b^2)
      nlinarith only [mul_le_mul_of_nonneg_right (le_max_left 1 weight) (sq_nonneg a),
        mul_le_mul_of_nonneg_right (le_max_right 1 weight) (sq_nonneg b)]
    have wt : weight*τ⁻¹=α*τ*h := by dsimp [weight]; field_simp
    have wt₂ : weight=α*τ^2*h := rfl
    have rateEq : rate*C=α*gap*m/2 := by dsimp [rate]; field_simp
    have vbd : V' z ≤ -α*(2*h*a^2+2*h*(τ*b)^2-2*(κ+h*τ)*a*b)+2*α*ε*(a^2+b^2) := by
      dsimp only [V']
      rw [real_inner_smul_right,inner_sub_right,real_inner_smul_right,real_inner_self_eq_norm_sq]
      change _ + weight*(2*(τ⁻¹*inner ℝ z.2 z.1-b^2)) ≤ _
      nlinarith only [mul_le_mul_of_nonneg_left grad hα.le,
        mul_le_mul_of_nonneg_left cross₂ (mul_nonneg hα.le (mul_nonneg hτ.le hh.le)),
        congrArg (fun u => u*inner ℝ z.2 z.1) wt,congrArg (fun u => u*b^2) wt₂]
    have gapBd := (mul_le_mul_of_nonneg_left mBd gapPos.le).trans mixBound
    have finalBd := mul_le_mul_of_nonneg_left cBd hrate.le
    rw [← mul_assoc,rateEq] at finalBd
    nlinarith only [vbd,finalBd,mul_le_mul_of_nonneg_left gapBd hα.le,
      congrArg (fun u => α*u*(a^2+b^2)) epsEq,
      mul_nonneg (mul_nonneg (mul_nonneg hα.le gapPos.le) hm.le) (add_nonneg (sq_nonneg a) (sq_nonneg b))]
  refine ⟨δ,hδ,rate,hrate,fun z inside hd init t ht => ?_⟩
  have der x (hx : 0 ≤ x) : HasDerivAt (fun s => V (z s)) (V' (z x)) x :=
    by
      have v : HasDerivAt (fun s => (z s).1) ((-α) • G (z x)) x := (hd x hx).fst
      have y : HasDerivAt (fun s => (z s).2) (τ⁻¹ • (z x).1-(z x).2) x := (hd x hx).snd
      exact v.norm_sq.add (y.norm_sq.const_mul weight)
  have trap x (hx : 0 ≤ x) : V (z x) ≤ δ := by
    apply image_le_of_deriv_right_lt_deriv_boundary (f := fun t => V (z t))
      (f' := fun t => V' (z t)) (B := fun _ => δ) (B' := fun _ => 0)
      (a := 0) (b := x) (fun t ht => (der t ht.1).continuousAt.continuousWithinAt)
      (fun t ht => (der t ht.1).hasDerivWithinAt) init.le (fun t => hasDerivAt_const t δ) _ ⟨hx,le_rfl⟩
    intro u hu he
    have h := derivBound (z u) (inside u hu.1).1 (inside u hu.1).2 he.le
    change V (z u)=δ at he; rw [he] at h
    exact h.trans_lt (mul_neg_of_neg_of_pos (neg_lt_zero.mpr hrate) hδ)
  let F := fun t => Real.exp (rate*t)*V (z t)
  have fd x hx := (((hasDerivAt_id x).const_mul rate).exp).mul (der x hx)
  have mon : AntitoneOn F (Ici 0) := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
    (fun x hx => (fd x hx).continuousAt.continuousWithinAt)
    (fun x hx => (fd x (interior_subset hx)).hasDerivWithinAt)
    (fun x hx => by
      have h := derivBound (z x) (inside x (interior_subset hx)).1 (inside x (interior_subset hx)).2 (trap x (interior_subset hx))
      dsimp; nlinarith only [mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos (rate*x)).le
        (show rate*V (z x)+V' (z x) ≤ 0 by linarith)])
  have fin := mon self_mem_Ici ht ht
  change Real.exp (rate*t)*V (z t) ≤ Real.exp (rate*0)*V (z 0) at fin
  rw [mul_zero,Real.exp_zero,one_mul] at fin
  rw [neg_mul,Real.exp_neg,inv_mul_eq_div]
  exact (le_div_iff₀ (Real.exp_pos _)).mpr (by simpa [mul_comm] using fin)

end PreferenceLearning
