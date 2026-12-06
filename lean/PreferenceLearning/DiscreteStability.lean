import Mathlib

namespace PreferenceLearning
open Set Filter
open scoped Topology
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Uniform exponential attraction of an equilibrium at the origin. -/
def ExponentiallyStableMap (F : E → E) : Prop :=
  ∃ δ > 0, ∃ C > 0, ∃ q ∈ Ioo (0:ℝ) 1, ∀ x, ‖x‖ < δ → ∀ n : ℕ,
    ‖F^[n] x‖ ≤ C*q^n*‖x‖

/-- Arbitrarily small perturbations leave a fixed open ball. -/
def UnstableMap (F : E → E) : Prop :=
  ∃ ε > 0, ∀ δ > 0, ∃ x, ‖x‖ < δ ∧ ∃ n : ℕ, ε ≤ ‖F^[n] x‖

variable (T : E →L[ℝ] E) (F : E → E)

omit [FiniteDimensional ℝ E] in
theorem discrete_stable_of_opNorm_lt (hF : HasFDerivAt F T 0) (h0 : F 0=0) (small : ‖T‖ < 1) :
    ExponentiallyStableMap F := by
  let e := (1-‖T‖)/2
  have he : 0 < e := half_pos (sub_pos.mpr small)
  let c := ‖T‖+e
  have hc : c ∈ Ioo (0:ℝ) 1 := ⟨add_pos_of_nonneg_of_pos (norm_nonneg _) he,by dsimp [c,e]; linarith⟩
  obtain ⟨δ,hδ,hd⟩ := Metric.eventually_nhds_iff.mp (hF.isLittleO.bound he)
  have bound x (hx : ‖x‖ < δ) : ‖F x‖ ≤ c*‖x‖ := by
    have h := hd (by simpa using hx)
    simp only [h0,sub_zero] at h
    nlinarith only [norm_le_norm_sub_add (F x) (T x),h,T.le_opNorm x,show c=‖T‖+e from rfl]
  refine ⟨δ,hδ,1,one_pos,c,hc,fun x hx n => ?_⟩
  rw [one_mul]
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply',pow_succ',mul_assoc]
    have h := (mul_le_mul_of_nonneg_right (pow_le_one₀ hc.1.le hc.2.le (n := n)) (norm_nonneg x))
    exact (bound _ ((ih.trans (by simpa using h)).trans_lt hx)).trans (by gcongr)

/-- The logarithmic convexity estimate for powers of a real normal operator
forces the strict threshold, including exclusion of exponential decay at equality. -/
theorem discrete_stable_iff_of_normal (normal : ∀ x, ‖T.adjoint x‖=‖T x‖)
    (hF : HasFDerivAt F T 0) (h0 : F 0=0) :
    ExponentiallyStableMap F ↔ ‖T‖ < 1 := by
  refine ⟨?_,discrete_stable_of_opNorm_lt T F hF h0⟩
  rintro ⟨δ,hδ,C,hC,q,hq,stab⟩
  by_contra! hn
  obtain ⟨c,hqc,hc⟩ := exists_between (hq.2.trans_le hn)
  have cp := hq.1.trans hqc
  have exist : ∃ x,c*‖x‖ < ‖T x‖ := by
    by_contra! H
    exact hc.not_ge (T.opNorm_le_bound cp.le H)
  obtain ⟨x,hx⟩ := exist
  have nx : x ≠ 0 := by rintro rfl; simp at hx
  have logconv v : ‖T v‖^2 ≤ ‖T (T v)‖*‖v‖ := by
    have h := real_inner_le_norm (T.adjoint (T v)) v
    rwa [T.adjoint_inner_left,real_inner_self_eq_norm_sq,normal] at h
  have slope (n : ℕ) : c*‖(T^n) x‖ < ‖T ((T^n) x)‖ := by
    induction n with
    | zero => simpa using hx
    | succ n ih =>
      rw [pow_succ',ContinuousLinearMap.mul_apply]
      let w := (T^n) x
      change c*‖w‖ < ‖T w‖ at ih
      change c*‖T w‖ < ‖T (T w)‖
      have p : 0 < ‖T w‖ := (mul_nonneg cp.le (norm_nonneg _)).trans_lt ih
      have pw : 0 < ‖w‖ := norm_pos_iff.mpr (by rintro H; simp [H] at ih)
      apply (mul_lt_mul_iff_left₀ pw).mp
      nlinarith only [mul_lt_mul_of_pos_right ih p,logconv w]
  have powers (n : ℕ) : c^n*‖x‖ ≤ ‖(T^n) x‖ := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [pow_succ',pow_succ',ContinuousLinearMap.mul_apply,mul_assoc]
      exact (mul_le_mul_of_nonneg_left ih cp.le).trans (slope n).le
  have Ub n : ‖T^n‖ ≤ C*q^n := by
    apply (hF.iterate h0 n).le_of_lip' (mul_nonneg hC.le (pow_nonneg hq.1.le n))
    filter_upwards [Metric.ball_mem_nhds (0:E) hδ] with x hx
    simpa [Function.iterate_fixed h0] using stab x (by simpa using hx) n
  have frac : 1 < c/q := (one_lt_div hq.1).mpr hqc
  obtain ⟨n,hn⟩ := pow_unbounded_of_one_lt C frac
  have hl := (powers n).trans (((T^n).le_opNorm x).trans (mul_le_mul_of_nonneg_right (Ub n) (norm_nonneg _)))
  have hb := le_of_mul_le_mul_right hl (norm_pos_iff.mpr nx)
  rw [div_pow] at hn
  exact (lt_div_iff₀ (pow_pos hq.1 n)).mp hn |>.not_ge hb


private theorem quadratic_norm_change {U : Type*} [SeminormedAddCommGroup U] (a b : U) :
    |‖a‖^2-‖b‖^2| ≤ (‖a‖+‖b‖)*‖a-b‖ := by
  rw [show ‖a‖^2-‖b‖^2=(‖a‖+‖b‖)*(‖a‖-‖b‖) by ring,abs_mul,abs_of_nonneg (by positivity : 0 ≤ ‖a‖+‖b‖)]
  exact mul_le_mul_of_nonneg_left (abs_norm_sub_norm_le a b) (by positivity)

theorem discrete_unstable_of_normal (normal : ∀ x, ‖T.adjoint x‖=‖T x‖)
    (hF : HasFDerivAt F T 0) (h0 : F 0=0) (grow : 1 < ‖T‖) : UnstableMap F := by
  let H := T.adjoint ∘L T
  have gap : (1:ℝ) < ‖T‖^2 := by nlinarith
  obtain ⟨s,hs,avoid⟩ := (Ioo_infinite gap).exists_notMem_finite (Module.End.finite_spectrum H.toLinearMap)
  have sp : 0 < s := zero_lt_one.trans hs.1
  let A := H-s • ContinuousLinearMap.id ℝ E
  have inj : Function.Injective A := by
    apply (injective_iff_map_eq_zero A.toLinearMap).mpr
    intro v hv
    by_contra nv
    apply avoid
    apply Module.End.hasEigenvalue_iff_mem_spectrum.mp
    have eig : v ∈ Module.End.eigenspace H.toLinearMap s := Module.End.mem_eigenspace_iff.mpr
      (sub_eq_zero.mp (show H v-s • v=0 from hv))
    exact fun eqn => nv ((Submodule.mem_bot ℝ).mp (eqn ▸ eig))
  obtain ⟨K,hK,antilip⟩ := A.toLinearMap.injective_iff_antilipschitz.mp inj
  have kpos : 0 < (K:ℝ) := hK
  let μ := (K:ℝ)⁻¹^2
  have mp : 0 < μ := by dsimp [μ]; positivity
  have lower x : μ*‖x‖^2 ≤ ‖A x‖^2 := by
    have h : ‖x‖ ≤ (K:ℝ)*‖A x‖ := by simpa using antilip.le_mul_dist x 0
    have h' := (inv_mul_le_iff₀ kpos).mpr h
    simpa only [μ,← mul_pow] using pow_le_pow_left₀ (mul_nonneg (inv_pos.mpr kpos).le (norm_nonneg x)) h' 2
  let V := fun x => ‖T x‖^2-s*‖x‖^2
  have core x : V (T x)-s*V x=‖A x‖^2 := by
    change _ = ‖H x-s • x‖^2
    rw [norm_sub_sq_real,real_inner_smul_right,norm_smul,Real.norm_eq_abs,abs_of_pos sp]
    dsimp only [V,H,ContinuousLinearMap.comp_apply]
    rw [T.adjoint_inner_left,real_inner_self_eq_norm_sq,normal]
    ring
  let D := ‖T‖^2+s
  have dp : 0 < D := add_pos_of_nonneg_of_pos (sq_nonneg _) sp
  have diff u v : |V u-V v| ≤ D*(‖u‖+‖v‖)*‖u-v‖ := by
    have h := quadratic_norm_change (T u) (T v)
    rw [← map_sub] at h
    have h₁ : |‖T u‖^2-‖T v‖^2| ≤ (‖T‖*‖u‖+‖T‖*‖v‖)*(‖T‖*‖u-v‖) :=
      h.trans (mul_le_mul (add_le_add (T.le_opNorm _) (T.le_opNorm _)) (T.le_opNorm _) (norm_nonneg _) (by positivity))
    rw [show V u-V v=(‖T u‖^2-‖T v‖^2)-s*(‖u‖^2-‖v‖^2) by dsimp [V]; ring]
    apply (abs_sub ..).trans
    rw [abs_mul,abs_of_pos sp]
    dsimp [D]
    nlinarith only [h₁,mul_le_mul_of_nonneg_left (quadratic_norm_change u v) sp.le]
  let B := 2*‖T‖+1
  have bp : 0 < B := by dsimp [B]; positivity
  let e := min 1 (μ/(D*B))
  have ep : 0 < e := lt_min one_pos (div_pos mp (mul_pos dp bp))
  have e1 : e ≤ 1 := min_le_left ..
  have e₂ : e*(D*B) ≤ μ := (le_div_iff₀ (mul_pos dp bp)).mp (min_le_right ..)
  obtain ⟨R,hR,hr⟩ := Metric.eventually_nhds_iff.mp (hF.isLittleO.bound ep)
  have growth x (hx : ‖x‖ < R) : s*V x ≤ V (F x) := by
    have err := hr (by simpa using hx)
    simp only [h0,sub_zero] at err
    have n : ‖F x‖+‖T x‖ ≤ B*‖x‖ := by
      dsimp [B]; nlinarith only [norm_le_norm_sub_add (F x) (T x),err,T.le_opNorm x,
        mul_le_mul_of_nonneg_right e1 (norm_nonneg x)]
    have d := (diff (F x) (T x)).trans (mul_le_mul (mul_le_mul_of_nonneg_left n dp.le) err (norm_nonneg _) (by positivity))
    have l := (abs_le.mp d).1
    nlinarith only [l,lower x,core x,mul_le_mul_of_nonneg_right e₂ (sq_nonneg ‖x‖)]
  have cp : Real.sqrt s < ‖T‖ := by nlinarith [Real.sq_sqrt sp.le,hs.2,Real.sqrt_nonneg s]
  obtain ⟨u,hu⟩ : ∃ u,Real.sqrt s*‖u‖ < ‖T u‖ := by
    by_contra! h; exact cp.not_ge (T.opNorm_le_bound (Real.sqrt_nonneg _) h)
  have vp : 0 < V u := by
    have o := mul_self_lt_mul_self (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg u)) hu
    dsimp [V]; nlinarith only [o,congrArg (fun z => z*‖u‖^2) (Real.sq_sqrt sp.le)]
  refine ⟨R,hR,fun δ hδ => ?_⟩
  let t := δ/(‖u‖+1)
  have tp : 0 < t := div_pos hδ (by positivity)
  let x := t • u
  have small : ‖x‖ < δ := by
    rw [show ‖x‖=t*‖u‖ by simp [x,norm_smul,abs_of_pos tp]]
    have eqn : t*(‖u‖+1)=δ := div_mul_cancel₀ _ (by positivity)
    linarith
  have vx : 0 < V x := by
    have eqn : V x=t^2*V u := by simp [V,x,map_smul,norm_smul,abs_of_pos tp]; ring
    rw [eqn]; positivity
  refine ⟨x,small,?_⟩
  by_contra! trapped
  have iter n : s^n*V x ≤ V (F^[n] x) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [pow_succ',mul_assoc,Function.iterate_succ_apply']
      exact (mul_le_mul_of_nonneg_left ih sp.le).trans (growth _ (trapped n))
  obtain ⟨n,hn⟩ := pow_unbounded_of_one_lt ((‖T‖*R)^2/V x) hs.1
  have hi : V (F^[n] x) ≤ (‖T‖*R)^2 := by
    let z := F^[n] x
    have le := (T.le_opNorm z).trans (mul_le_mul_of_nonneg_left (trapped n).le (norm_nonneg T))
    exact (sub_le_self _ (mul_nonneg sp.le (sq_nonneg _))).trans (pow_le_pow_left₀ (norm_nonneg _) le 2)
  exact ((div_lt_iff₀ vx).mp hn).not_ge ((iter n).trans hi)

end PreferenceLearning
