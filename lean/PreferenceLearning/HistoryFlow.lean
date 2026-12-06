import PreferenceLearning.Averaging
import Mathlib.Geometry.Manifold.IntegralCurve.UniformTime

namespace PreferenceLearning
open Finset Set Metric Manifold Filter
open scoped Topology NNReal

variable {ι : Type*} [Fintype ι] [Nonempty ι]

private noncomputable def field (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) (x : ι → ℝ) : ι → ℝ :=
  (response ρ τ (action A x)).mass - x

private theorem field_smooth (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) :
    ContDiff ℝ 1 (field A ρ τ) := by
  unfold field response softmax action
  fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')

omit [Nonempty ι] in
private theorem pool_norm (p : Pool ι) : ‖p.mass‖ ≤ 1 := by
  apply (pi_norm_le_iff_of_nonneg zero_le_one).2
  intro i
  rw [Real.norm_eq_abs,abs_of_pos (p.positive i),← p.total]
  exact single_le_sum (fun j _ => (p.positive j).le) (mem_univ i)

omit [Nonempty ι] in
/-- Every initial vector has a global integral curve in logarithmic time. -/
private theorem ambient_flow (B : (ι → ℝ) → Pool ι)
    (hs : ContDiff ℝ 1 (fun x => (B x).mass-x)) (p : ι → ℝ) :
    ∃ x : ℝ → ι → ℝ, x 0 = p ∧ ∀ t, HasDerivAt x ((B (x t)).mass-x t) t := by
  let f := fun x => (B x).mass-x
  have localFlow (y : ι → ℝ) : ∃ x : ℝ → ι → ℝ, x 0 = y ∧
      IsMIntegralCurveOn (I := 𝓘(ℝ,ι → ℝ)) x f (Ioo (-(1/2)) (1/2)) := by
    let a : ℝ≥0 := 1 + ‖y‖₊
    obtain ⟨K,hK⟩ := hs.contDiffOn.exists_lipschitzOnWith (s := closedBall y (a:ℝ))
      (by norm_num) (convex_closedBall _ _) (isCompact_closedBall _ _)
    let z : Icc (-(1/2):ℝ) (1/2) := ⟨0,by constructor <;> norm_num⟩
    have H : IsPicardLindelof (fun _ => f) z y a 0 (2*a) K := by
      refine IsPicardLindelof.of_time_independent ?_ hK ?_
      · intro x hx
        have d := mem_closedBall_iff_norm.mp hx
        calc
          ‖f x‖ ≤ ‖(B x).mass‖ + ‖x‖ := norm_sub_le ..
          _ ≤ 1 + (‖x-y‖ + ‖y‖) := add_le_add (pool_norm _) (norm_le_norm_sub_add _ _)
          _ ≤ _ := by simp [a] at d ⊢; linarith
      · norm_num [z]
        linarith
    obtain ⟨x,h0,hx⟩ := H.exists_eq_forall_mem_Icc_hasDerivWithinAt₀
    refine ⟨x,h0,fun t ht => ?_⟩
    apply hasMFDerivWithinAt_iff_hasFDerivWithinAt.mpr
    exact ((hx t ⟨ht.1.le,ht.2.le⟩).mono Ioo_subset_Icc_self).hasFDerivWithinAt
  obtain ⟨x,h0,hx⟩ := exists_isMIntegralCurve_of_isMIntegralCurveOn
    (I := 𝓘(ℝ,ι → ℝ)) (v := f) (contMDiff_vectorSpace_iff_contDiff.mpr hs)
    (by norm_num : (0:ℝ) < 1/2) localFlow p
  refine ⟨x,h0,fun t => ?_⟩
  have h := (hasMFDerivAt_iff_hasFDerivAt.mp (hx t)).hasDerivAt
  change HasDerivAt x ((1:ℝ) • f (x t)) t at h
  simpa only [one_smul] using h


omit [Nonempty ι] in
/-- Global logarithmic-time flow for a smooth, probability-valued response. -/
theorem smooth_pool_flow (B : (ι → ℝ) → Pool ι) (p₀ : Pool ι)
    (hs : ContDiff ℝ 1 (fun x => (B x).mass-x)) :
    ∃ p : ℝ → Pool ι, p 0 = p₀ ∧ ∀ t ≥ 0, HasDerivAt (fun s => (p s).mass)
      ((B (p t).mass).mass-(p t).mass) t := by
  classical
  obtain ⟨x,h0,hx⟩ := ambient_flow B hs p₀.mass
  let b := fun t => B (x t)
  have hcoord t i : HasDerivAt (fun s => x s i) ((b t).mass i-x t i) t :=
    hasDerivAt_pi.mp (hx t) i
  have htotal (t) : HasDerivAt (fun s => ∑ i, x s i) (1-∑ i, x t i) t := by
    simpa only [sum_sub_distrib,(b t).total] using
      (HasDerivAt.fun_sum (u := univ) (fun i _ => hcoord t i))
  have hc t : HasDerivAt (fun s => Real.exp s*((∑ i, x s i)-1)) 0 t := by
    convert (Real.hasDerivAt_exp t).mul ((htotal t).sub_const 1) using 1
    ring
  have ht t : ∑ i, x t i = 1 := by
    have eqn := is_const_of_deriv_eq_zero (fun s => (hc s).differentiableAt)
      (fun s => (hc s).deriv) t 0
    simp only [h0,p₀.total,sub_self,mul_zero,mul_eq_zero,(Real.exp_pos _).ne',false_or] at eqn
    exact sub_eq_zero.mp eqn
  have pos (t) (ht : 0 ≤ t) (i) : 0 < x t i := by
    have hprod s : HasDerivAt (fun u => Real.exp u*x u i) (Real.exp s*(b s).mass i) s := by
      convert (Real.hasDerivAt_exp s).mul (hcoord s i) using 1
      ring
    have h := monotone_of_hasDerivAt_nonneg hprod (fun s => (mul_pos (Real.exp_pos _) ((b s).positive i)).le) ht
    simp only [Real.exp_zero,one_mul,h0] at h
    exact pos_of_mul_pos_right (((p₀.positive i).trans_le h)) (Real.exp_pos _).le
  let p := fun s => if h : ∀ i, 0 < x s i then (⟨x s,h,ht s⟩ : Pool ι) else p₀
  have near (t) (ht : 0 ≤ t) : (fun s => (p s).mass) =ᶠ[𝓝 t] x := by
    have he : ∀ᶠ s in 𝓝 t, ∀ i, 0 < x s i := eventually_all.mpr fun i =>
      (hcoord t i).continuousAt.eventually (lt_mem_nhds (pos t ht i))
    filter_upwards [he] with s hs
    simp [p,hs]
  refine ⟨p,Pool.ext ((near 0 le_rfl).eq_of_nhds.trans h0),fun t ht₀ => ?_⟩
  rw [(near t ht₀).eq_of_nhds]
  exact (hx t).congr_of_eventuallyEq (near t ht₀)


/-- Full-support solution of the IPO history equation on nonnegative physical time. -/
def IsIPOHistory (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) (p : ℝ → Pool ι) : Prop :=
  ∀ t ≥ 0, ∀ i, HasDerivAt (fun s => (p s).mass i)
    (((response ρ τ (action A (p t).mass)).mass i - (p t).mass i)/(1+t)) t

theorem ipo_history_wellposed (A : ι → ι → ℝ) (ρ p₀ : Pool ι) (τ : ℝ) :
    ∃ p : ℝ → Pool ι, p 0 = p₀ ∧ IsIPOHistory A ρ τ p ∧
      ∀ q, q 0 = p₀ → IsIPOHistory A ρ τ q → EqOn p q (Ici 0) := by
  obtain ⟨x,h0,hx⟩ := smooth_pool_flow (fun x => response ρ τ (action A x)) p₀ (field_smooth A ρ τ)
  let p := fun t => x (Real.log (1+t))
  have p0 : p 0 = p₀ := by simpa [p] using h0
  refine ⟨p,p0,?_,?_⟩
  · intro t ht i
    have ht' : 1 ≤ 1+t := by linarith
    have hc := (hasDerivAt_pi.mp (hx _ (Real.log_nonneg ht')) i).comp t
      (((hasDerivAt_id t).const_add 1).log (by linarith : (1:ℝ)+t ≠ 0))
    simpa [Function.comp_def,p,field,div_eq_mul_inv,mul_comm] using hc
  · intro q hq0 hq t ht
    change 0 ≤ t at ht
    let y := fun s : ℝ => (q (Real.exp s-1)).mass
    have hy (s : ℝ) (hs : 0 ≤ s) : HasDerivAt y (field A ρ τ (y s)) s := by
      apply hasDerivAt_pi.mpr
      intro i
      have hd := (hq _ (sub_nonneg.mpr (Real.one_le_exp hs)) i).comp s
        ((Real.hasDerivAt_exp s).sub_const 1)
      convert hd using 1
      simp [field,y,show 1+(Real.exp s-1) = Real.exp s by ring, (Real.exp_pos s).ne']
    obtain ⟨K,hK⟩ := (field_smooth A ρ τ).contDiffOn.exists_lipschitzOnWith
      (s := stdSimplex ℝ ι) (by norm_num) (convex_stdSimplex ℝ ι) (isCompact_stdSimplex ℝ ι)
    let T := Real.log (1+t)
    have hT : 0 ≤ T := Real.log_nonneg (by linarith)
    have simplex (v : Pool ι) : v.mass ∈ stdSimplex ℝ ι := ⟨fun i => (v.positive i).le,v.total⟩
    have e := ODE_solution_unique_of_mem_Icc_right (v := fun _ => field A ρ τ)
      (s := fun _ => stdSimplex ℝ ι) (a := 0) (b := T)
      (fun _ _ => hK) (fun s hs => (hx s hs.1).continuousAt.continuousWithinAt)
      (fun s hs => (hx s hs.1).hasDerivWithinAt) (fun s _ => simplex (x s))
      (fun s hs => (hy s hs.1).continuousAt.continuousWithinAt)
      (fun s hs => (hy s hs.1).hasDerivWithinAt) (fun s _ => simplex _)
      (by simp [y,hq0,h0])
    have eqn := e (show T ∈ Icc 0 T from ⟨hT,le_rfl⟩)
    apply Pool.ext
    simpa [y,T,p,add_comm (1:ℝ) t,Real.exp_log (by linarith : 0 < t+1)] using eqn

/-- From every full-support initialization, the unique IPO history trajectory satisfies
the physical-time gap rate and both policy convergence conclusions. -/
theorem ipo_history_from_start (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j)
    (ρ p₀ : Pool ι) {τ : ℝ} (hτ : 0 < τ) :
    ∃ p : ℝ → Pool ι, p 0 = p₀ ∧ IsIPOHistory A ρ τ p ∧
      (∀ t ≥ 0, gap A ρ τ (p t).mass ≤ gap A ρ τ p₀.mass / (1+t)) ∧
      ∃ q : Pool ι, (∀ v ∈ stdSimplex ℝ ι, gain A ρ τ q.mass v ≤ 0) ∧
        Tendsto (fun t => (p t).mass) atTop (𝓝 q.mass) ∧
        Tendsto (fun t => (response ρ τ (action A (p t).mass)).mass) atTop (𝓝 q.mass) := by
  obtain ⟨p,h0,hp,_⟩ := ipo_history_wellposed A ρ p₀ τ
  exact ⟨p,h0,hp,by simpa only [h0] using ipo_history_convergence A hA ρ hτ p hp⟩

end PreferenceLearning
