import PreferenceLearning.DampedPolicy

namespace PreferenceLearning
open Set Finset Filter
open scoped Topology
variable {ι : Type*} [Fintype ι] [Nonempty ι]

private noncomputable def ipoCoordinates (p : Pool ι) : (ι → ℝ) →L[ℝ] EuclideanSpace ℝ ι :=
  LinearMap.toContinuousLinearMap {
    toFun := fun d => WithLp.toLp 2 (fun i => d i / Real.sqrt (p.mass i))
    map_add' := by intro x y; ext i; exact add_div ..
    map_smul' := by intro c x; ext i; exact mul_div_assoc .. }

omit [Nonempty ι] in
private theorem ipoCoordinates_injective (p : Pool ι) : Function.Injective (ipoCoordinates p) := by
  intro x y eqn; funext i
  have h := congrArg (fun v : EuclideanSpace ℝ ι => v i) eqn
  change x i/Real.sqrt (p.mass i)=y i/Real.sqrt (p.mass i) at h
  exact (div_left_inj' (Real.sqrt_pos.mpr (p.positive i)).ne').mp h

/-- The IPO policy derivative is skew on centered mass perturbations in the
inverse categorical-covariance metric at equilibrium. -/
theorem ipo_equilibrium_linearization (A : ι → ι → ℝ) (ha : ∀ i j,A j i= -A i j)
    (ρ p : Pool ι) {τ : ℝ} (hτ : 0 < τ) (hp : (response ρ τ (action A p.mass)).mass=p.mass) :
    let Q := fun x => (response ρ τ (action A x)).mass
    DifferentiableAt ℝ Q p.mass ∧ ∀ d : ι → ℝ,(∑ i,d i)=0 →
      inner ℝ (ipoCoordinates p d) (ipoCoordinates p (fderiv ℝ Q p.mass d))=0 := by
  intro Q
  let R := fun s => (response ρ τ s).mass
  let B : (ι → ℝ) →L[ℝ] (ι → ℝ) := LinearMap.toContinuousLinearMap {
    toFun := action A
    map_add' := by intro x y; ext i; simp [action,mul_add,sum_add_distrib]
    map_smul' := by intro c x; ext i; simp [action,mul_left_comm (A i _) c,← mul_sum] }
  have dq := (gibbs_derivative_bounds ρ hτ (action A p.mass)).1.comp p.mass B.hasFDerivAt
  change HasFDerivAt (R ∘ B) (fderiv ℝ R (action A p.mass) ∘L B) p.mass at dq
  refine ⟨dq.differentiableAt,fun d hd => ?_⟩
  let avg := ∑ j,p.mass j*(B d j)
  have formula i : fderiv ℝ Q p.mass d i=p.mass i*((B d i-avg)/τ) := by
    change fderiv ℝ (R ∘ B) p.mass d i=_
    rw [dq.fderiv]
    simpa only [ContinuousLinearMap.comp_apply,hp,avg] using
      ((gibbs_derivative_bounds ρ hτ (action A p.mass)).2 (B d)).1 i
  rw [PiLp.inner_apply]
  change ∑ i,((fderiv ℝ Q p.mass d i)/Real.sqrt (p.mass i))*(d i/Real.sqrt (p.mass i))=0
  have term i : (fderiv ℝ Q p.mass d i/Real.sqrt (p.mass i))*(d i/Real.sqrt (p.mass i)) =
      (d i*B d i-d i*avg)/τ := by
    rw [formula]; field_simp [hτ.ne',(Real.sqrt_pos.mpr (p.positive i)).ne']
    nlinarith only [congrArg (fun z => (d i*B d i-d i*avg)*z) (Real.sq_sqrt (p.positive i).le)]
  simp only [term,← sum_div,sum_sub_distrib,← sum_mul,hd,zero_mul,sub_zero,
    show (∑ i,d i*B d i)=0 from skew_quadratic A ha d,zero_div]

/-- For both on-policy learning rules every sufficiently small fixed logit step
is locally exponentially stable at every interior fixed point. -/
theorem on_policy_small_steps (P : ι → ι → ℝ) (hP : Admissible P) (ρ p : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) :
    let A := fun i j => P i j-1/2
    let I := fun q : Pool ι => response ρ τ (action A q.mass)
    (I p=p → ∃ η₀ > 0, ∀ η ∈ Ioo (0:ℝ) η₀, LocallyGeometric (dampedPolicy I η) p) ∧
    (IsDpoFixed P ρ τ p p → ∃ η₀ > 0, ∀ η ∈ Ioo (0:ℝ) η₀,
      LocallyGeometric (dampedPolicy (dpoResponse P hP ρ τ) η) p) := by
  intro A I
  constructor
  · intro hp
    let Q := fun x => (response ρ τ (action A x)).mass
    have sk i j : A j i= -A i j := by dsimp [A]; linarith [hP.reciprocal i j]
    have eqn : Q p.mass=p.mass := congrArg Pool.mass hp
    obtain ⟨hd,orth⟩ := ipo_equilibrium_linearization A sk ρ p hτ eqn
    exact small_damped_steps p I Q hd eqn (Eventually.of_forall fun x q hx => hx ▸ rfl)
      (fun x => (response ρ τ (action A x)).total) _ (ipoCoordinates_injective p) orth
  · intro hp
    obtain ⟨Q,r,hd,eqn,agree,mass,orth⟩ := dpo_equilibrium_linearization_normalized hP ρ p hτ hp
    exact small_damped_steps p _ Q (hd.differentiableAt (by simp)) eqn agree mass _
      (hessianCoordinates_injective p r) (fun d _ => orth d)

end PreferenceLearning
