import PreferenceLearning.DpoHistory

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The weighted edge differences represent the fitted-score Hessian on simplex
perturbations. The extra coordinate detects the total mass on the ambient space. -/
noncomputable def hessianCoordinates (p : Pool ι) (r : ι → ℝ) :
    (ι → ℝ) →L[ℝ] EuclideanSpace ℝ (Option (ι × ι)) :=
  LinearMap.toContinuousLinearMap {
    toFun := fun d => WithLp.toLp 2 (fun a => match a with
      | none => ∑ i,d i
      | some (i,j) => Real.sqrt (p.mass i*p.mass j*linkSlope (r i-r j))*(d i/p.mass i-d j/p.mass j))
    map_add' := by
      intro d e
      ext a
      cases a with
      | none => exact sum_add_distrib
      | some ij => dsimp; ring
    map_smul' := by
      intro c d
      ext a
      cases a with
      | none => exact (mul_sum ..).symm
      | some ij => dsimp; ring }

theorem hessianCoordinates_injective (p : Pool ι) (r : ι → ℝ) :
    Function.Injective (hessianCoordinates p r) := by
  apply (injective_iff_map_eq_zero (hessianCoordinates p r).toLinearMap).mpr
  intro d hd
  have h := congrArg (fun z : EuclideanSpace ℝ (Option (ι × ι)) => z none) hd
  change ∑ i,d i=0 at h
  let k : ι := Classical.choice inferInstance
  have eqn i : d i=(d k/p.mass k)*p.mass i := by
    have e := congrArg (fun z : EuclideanSpace ℝ (Option (ι × ι)) => z (some (i,k))) hd
    change Real.sqrt (_*_*linkSlope (r i-r k))*(d i/p.mass i-d k/p.mass k)=0 at e
    have hp := Real.sqrt_pos.mpr (mul_pos (mul_pos (p.positive i) (p.positive k)) (linkSlope_pos (r i-r k)))
    exact (div_eq_iff (p.positive i).ne').mp (sub_eq_zero.mp ((mul_eq_zero.mp e).resolve_left hp.ne'))
  have hk : d k/p.mass k=0 := by
    rw [sum_congr rfl (fun i _ => eqn i),← mul_sum,p.total,mul_one] at h
    exact h
  funext i
  exact (eqn i).trans (by rw [hk,zero_mul]; rfl)

private theorem slope_symm (x y : ℝ) : linkSlope (x-y)=linkSlope (y-x) := by
  rw [show y-x = -(x-y) by ring,linkSlope,linkSlope,link_neg]; ring

/-- In Hessian coordinates, the derivative of the true response at its own fixed
point is skew for the energy inner product, in every finite dimension. -/
theorem dpo_equilibrium_linearization_normalized {P : ι → ι → ℝ} (hP : Admissible P) (ρ p : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) (hf : IsDpoFixed P ρ τ p p) :
    ∃ (Q : (ι → ℝ) → ι → ℝ) (r : ι → ℝ), ContDiffAt ℝ ∞ Q p.mass ∧ Q p.mass=p.mass ∧
      (∀ᶠ x in 𝓝 p.mass, ∀ ν : Pool ι, ν.mass=x → Q x=(dpoResponse P hP ρ τ ν).mass) ∧
      (∀ x, ∑ i,Q x i=1) ∧ ∀ d, inner ℝ (hessianCoordinates p r d)
        (hessianCoordinates p r (fderiv ℝ Q p.mass d))=0 := by
  let r := (weighted_ranking P hP p).exists.choose
  have hr : IsFit P p r := (weighted_ranking P hP p).exists.choose_spec.2.2.1
  obtain ⟨s,hs,hresp⟩ := hf
  have eqp : (response ρ τ r).mass=p.mass := by
    rw [← dpo_response_eq_fit hP ρ p τ hr,dpo_response_eq_fit hP ρ p τ hs,hresp]
  have hc : ∑ i,r i=0 := (weighted_ranking P hP p).exists.choose_spec.1
  obtain ⟨g,hg,hgr,he,dt⟩ := fit_tangent_equation hP p r hr hc
  let R := fun x => (response ρ τ x).mass
  let Q := R ∘ g
  have hsR : ContDiff ℝ ∞ R := by
    unfold R response softmax
    fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  refine ⟨Q,r,hsR.contDiffAt.comp _ hg,?_,?_,fun x => (response ρ τ (g x)).total,fun d => ?_⟩
  · simpa [Q,R,hgr,Function.comp_def] using eqp
  · filter_upwards [he] with x hx ν hν
    exact congrArg Pool.mass (dpo_response_eq_fit hP ρ ν τ (hx.2 ν hν)).symm
  let v := fderiv ℝ g p.mass d
  let q := fderiv ℝ Q p.mass d
  have qr : q = fderiv ℝ R r v := by
    simp only [q,Q,fderiv_comp _ (hsR.differentiable (by simp) _) (hg.differentiableAt (by simp)),
      ContinuousLinearMap.comp_apply,hgr,v]
  let avg := ∑ j,p.mass j*v j
  have qi (i) : q i = p.mass i*((v i-avg)/τ) := by
    rw [qr]
    simpa only [R,eqp,avg] using ((gibbs_derivative_bounds ρ hτ r).2 v).1 i
  have sq : ∑ j,q j=0 := by
    simp only [qi,mul_div_assoc',← sum_div,mul_sub,sum_sub_distrib,← sum_mul,p.total,one_mul,avg,sub_self,zero_div]
  have qdiff i j : q i/p.mass i-q j/p.mass j=(v i-v j)/τ := by
    rw [qi,qi]; field_simp [(p.positive i).ne',(p.positive j).ne',hτ.ne']; ring
  let W := fun i j => p.mass i*p.mass j*linkSlope (r i-r j)
  let u := fun i => d i/p.mass i
  let T := fun i j => link (r i-r j)-P i j
  have hsk i j : T j i = -T i j := by
    dsimp [T]; rw [show r j-r i = -(r i-r j) by ring,link_neg]; linarith [hP.reciprocal i j]
  have ws i j : W j i = W i j := by dsimp [W]; rw [slope_symm (r j)]; ring
  have row (i) : (∑ j, W i j*u i*(v i-v j)) = -d i*action T d i := by
    calc
      _ = d i*∑ j,p.mass j*(linkSlope (r i-r j)*(v i-v j)) := by
        rw [mul_sum]; apply sum_congr rfl; intro j _; dsimp [W,u]; field_simp [(p.positive i).ne']
      _ = _ := by rw [show (∑ j,p.mass j*(linkSlope (r i-r j)*(v i-v j))) = -(∑ j,d j*T i j) from dt d i]
                  simp [action,mul_comm]
  have first : (∑ i, ∑ j,W i j*u i*(v i-v j))=0 := by
    simp only [row,neg_mul,sum_neg_distrib,skew_quadratic _ hsk,neg_zero]
  have second : (∑ i, ∑ j,W i j*u j*(v i-v j))=0 := by
    rw [sum_comm]
    convert congrArg Neg.neg first using 1
    · simp only [← sum_neg_distrib]
      apply sum_congr rfl; intro i _; apply sum_congr rfl; intro j _; rw [ws j i]; ring
    · simp
  change inner ℝ (hessianCoordinates p r d) (hessianCoordinates p r q)=0
  rw [PiLp.inner_apply,Fintype.sum_option]
  change (∑ i,q i)*(∑ i,d i) + ∑ ij : ι × ι,
    (Real.sqrt (W ij.1 ij.2)*(q ij.1/p.mass ij.1-q ij.2/p.mass ij.2))*
    (Real.sqrt (W ij.1 ij.2)*(u ij.1-u ij.2))=0
  rw [sq,zero_mul,zero_add,Fintype.sum_prod_type]
  have term i j : Real.sqrt (W i j)*(q i/p.mass i-q j/p.mass j)*
      (Real.sqrt (W i j)*(u i-u j)) =
      (W i j*u i*(v i-v j)-W i j*u j*(v i-v j))/τ := by
    rw [qdiff]
    have hw : 0 ≤ W i j := (mul_pos (mul_pos (p.positive i) (p.positive j)) (linkSlope_pos _)).le
    linear_combination (norm := ring_nf) (v i-v j)*(u i-u j)/τ*(Real.sq_sqrt hw)
  simp only [term,← sum_div,sum_sub_distrib,first,second,sub_self,zero_div]

theorem dpo_equilibrium_linearization {P : ι → ι → ℝ} (hP : Admissible P) (ρ p : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) (hf : IsDpoFixed P ρ τ p p) :
    ∃ (Q : (ι → ℝ) → ι → ℝ) (r : ι → ℝ), ContDiffAt ℝ ∞ Q p.mass ∧ Q p.mass=p.mass ∧
      (∀ᶠ x in 𝓝 p.mass, ∀ ν : Pool ι, ν.mass=x → Q x=(dpoResponse P hP ρ τ ν).mass) ∧
      ∀ d, inner ℝ (hessianCoordinates p r d)
        (hessianCoordinates p r (fderiv ℝ Q p.mass d))=0 := by
  obtain ⟨Q,r,hq,hp,ha,_,sk⟩ := dpo_equilibrium_linearization_normalized hP ρ p hτ hf
  exact ⟨Q,r,hq,hp,ha,sk⟩

end PreferenceLearning
