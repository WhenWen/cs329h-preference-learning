import PreferenceLearning.DpoLinearization

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- In logarithmic history time the equilibrium is locally exponentially stable
at every temperature. The Hessian coordinates give upper and lower norm bounds;
in these coordinates the squared distance decays at least as fast as exp(-t). -/
theorem dpo_history_local_exponential {P : ι → ι → ℝ} (hP : Admissible P) (ρ p : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) (hf : IsDpoFixed P ρ τ p p) :
    ∃ (r : ι → ℝ) (a b δ : ℝ), 0 < a ∧ 0 < b ∧ 0 < δ ∧
      (∀ d, a*‖d‖ ≤ ‖hessianCoordinates p r d‖ ∧ ‖hessianCoordinates p r d‖ ≤ b*‖d‖) ∧
      ∀ γ : ℝ → Pool ι, IsDpoHistory P hP ρ τ γ → ‖(γ 0).mass-p.mass‖ < δ → ∀ t ≥ 0,
        ‖hessianCoordinates p r ((γ t).mass-p.mass)‖^2 ≤
          Real.exp (-t)*‖hessianCoordinates p r ((γ 0).mass-p.mass)‖^2 := by
  obtain ⟨Q,r,hQ,Qp,agree,sk⟩ := dpo_equilibrium_linearization hP ρ p hτ hf
  let L := hessianCoordinates p r
  obtain ⟨K,hK,anti⟩ := L.toLinearMap.injective_iff_antilipschitz.mp (hessianCoordinates_injective p r)
  have hK' : 0 < (K:ℝ) := hK
  have lo (d) : ‖d‖ ≤ (K:ℝ)*‖L d‖ := by
    simpa using anti.le_mul_dist d 0
  let b := ‖L‖+1
  have hb : 0 < b := by dsimp [b]; positivity
  have hi d : ‖L d‖ ≤ b*‖d‖ := (L.le_opNorm d).trans (by dsimp [b]; nlinarith [norm_nonneg d])
  let J := fderiv ℝ Q p.mass
  let c := (4*b*(K:ℝ))⁻¹
  have hc : 0 < c := by dsimp [c]; positivity
  have small := (hQ.differentiableAt (by simp)).hasFDerivAt.isLittleO.bound hc
  have nb : ∀ᶠ x in 𝓝 p.mass, (∀ ν : Pool ι, ν.mass=x → Q x=(dpoResponse P hP ρ τ ν).mass) ∧
      ‖Q x-p.mass-J (x-p.mass)‖ ≤ c*‖x-p.mass‖ := by
    filter_upwards [agree,small] with x hx hs
    exact ⟨hx,by simpa only [Qp] using hs⟩
  obtain ⟨R,hR,inBall⟩ := Metric.eventually_nhds_iff.mp nb
  let B := R/(2*(K:ℝ))
  have hB : 0 < B := div_pos hR (by positivity)
  refine ⟨r,(K:ℝ)⁻¹,b,B/b,inv_pos.mpr hK',hb,div_pos hB hb,?_,?_⟩
  · intro d
    exact ⟨(inv_mul_le_iff₀ hK').mpr (lo d),hi d⟩
  intro γ hγ hinit t ht
  let d := fun s => (γ s).mass-p.mass
  let v := fun s => (dpoResponse P hP ρ τ (γ s)).mass-(γ s).mass
  let V := fun s => ‖L (d s)‖^2
  let V' := fun s => 2*inner ℝ (L (d s)) (L (v s))
  have deriv (s) (hs : 0 ≤ s) : HasDerivAt V (V' s) s :=
    (L.hasFDerivAt.comp_hasDerivAt s ((hγ s hs).sub_const p.mass)).norm_sq
  have decrease s (hne : ‖L (d s)‖ ≤ B) : V' s ≤ -(3/2)*V s := by
    have close : dist (γ s).mass p.mass < R := by
      rw [dist_eq_norm]
      calc ‖d s‖ ≤ (K:ℝ)*‖L (d s)‖ := lo _
           _ ≤ (K:ℝ)*B := by gcongr
           _ < R := by dsimp [B]; field_simp; linarith
    obtain ⟨he,hm⟩ := inBall close
    let e := Q (γ s).mass-p.mass-J (d s)
    have rem : ‖L e‖ ≤ ‖L (d s)‖/4 := calc
      _ ≤ b*‖e‖ := hi e
      _ ≤ b*(c*‖d s‖) := by gcongr
      _ ≤ b*(c*((K:ℝ)*‖L (d s)‖)) := by gcongr; exact lo _
      _ = _ := by dsimp [c]; field_simp
    have de : v s = J (d s)-d s+e := by
      dsimp [v,e,d]; rw [he (γ s) rfl]; abel
    have innerBd := (real_inner_le_norm (L (d s)) (L e)).trans (mul_le_mul_of_nonneg_left rem (norm_nonneg _))
    dsimp only [V',V]
    rw [de,map_add,map_sub L (J (d s)) (d s),inner_add_right,inner_sub_right,
      show inner ℝ (L (d s)) (L (J (d s)))=0 from sk _,real_inner_self_eq_norm_sq]
    linarith [innerBd]
  have init : ‖L (d 0)‖ < B := (hi _).trans_lt (by
    have := (lt_div_iff₀ hb).mp hinit; simpa [mul_comm,d] using this)
  have confined (s) (hs : 0 ≤ s) : ‖L (d s)‖ ≤ B := by
    have barrier : V s ≤ B^2 := by
      apply image_le_of_deriv_right_lt_deriv_boundary (f := V) (f' := V')
        (B := fun _ => B^2) (B' := fun _ => 0) (a := 0) (b := s)
        (fun x hx => (deriv x hx.1).continuousAt.continuousWithinAt)
        (fun x hx => (deriv x hx.1).hasDerivWithinAt) _ (fun x => hasDerivAt_const x _) _ ⟨hs,le_rfl⟩
      · exact sq_le_sq' (by linarith [norm_nonneg (L (d 0))]) init.le
      · intro x hx eqn
        have normBound : ‖L (d x)‖ ≤ B := by change ‖L (d x)‖^2=B^2 at eqn; nlinarith
        linarith [decrease x normBound,sq_pos_of_pos hB]
    change ‖L (d s)‖^2 ≤ B^2 at barrier
    nlinarith
  let weighted := fun s => Real.exp s*V s
  have der s hs := (Real.hasDerivAt_exp s).mul (deriv s hs)
  have mon : AntitoneOn weighted (Ici 0) :=
    antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
      (fun x hx => (der x hx).continuousAt.continuousWithinAt)
      (fun x hx => (der x (interior_subset hx)).hasDerivWithinAt)
      (fun x hx => by
        have hv : 0 ≤ V x := sq_nonneg _
        have h := decrease x (confined x (interior_subset hx))
        nlinarith [mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos x).le
          (show V x+V' x ≤ 0 by linarith)])
  have lim := mon self_mem_Ici ht ht
  change Real.exp t*V t ≤ Real.exp 0*V 0 at lim
  rw [Real.exp_zero,one_mul] at lim
  rw [Real.exp_neg,inv_mul_eq_div]
  exact (le_div_iff₀ (Real.exp_pos t)).mpr (by simpa [mul_comm,V,L,d] using lim)

end PreferenceLearning
