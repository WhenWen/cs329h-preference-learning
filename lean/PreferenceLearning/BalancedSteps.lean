import PreferenceLearning.BalancedScores
import PreferenceLearning.SkewStep

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology
variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def balancedStep (score : Pool ι → ι → ℝ) (τ η ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1)
    (x : Scores ι) : Scores ι :=
  let w := euclideanScores.symm x
  euclideanScores (step η (targetLogits uniformPool τ (score (mix (softmax w) uniformPool ε h₀ h₁))) w)

/-- Linearize the true damped logit update at zero under uniform reference and
baseline. This holds for either population score covered by the preceding lemma. -/
theorem balanced_step_jacobian [DecidableEq ι] (A : Matrix ι ι ℝ) (bal : ∀ i,∑ j,A i j=0)
    (score : Pool ι → ι → ℝ) (fit : BalancedScoreDerivative A score)
    (τ η ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    let n : ℝ := Fintype.card ι
    let F := balancedStep score τ η ε h₀ h₁
    let B := (A.toLpLin 2 2).toContinuousLinearMap
    F 0=0 ∧ HasFDerivAt F ((1-η) • ContinuousLinearMap.id ℝ (Scores ι)+(η*(1-ε)/(n*τ)) • B) 0 := by
  intro n F B
  let p : Pool ι := uniformPool
  have hn : n ≠ 0 := by dsimp [n]; exact_mod_cast (Fintype.card_ne_zero : Fintype.card ι ≠ 0)
  have pm i : p.mass i=1/n := uniform_mass i
  obtain ⟨g,hg,g0,agree,Dg⟩ := fit
  let S := fun z : ι → ℝ => mix (softmax z) p ε h₀ h₁
  have s0 : S 0=p := by ext i; change (1-ε)*p.mass i+ε*p.mass i=p.mass i; ring
  have sm : ContDiff ℝ 1 (fun z => (S z).mass) := by
    unfold S mix softmax
    fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  let U := fun z => step η (targetLogits p τ (g (S z).mass)) z
  have hg' : ContDiffAt ℝ 1 (fun z => g (S z).mass) 0 :=
    (show ContDiffAt ℝ 1 g (S 0).mass by rw [s0]; exact hg).comp (f := fun z => (S z).mass) (0 : ι → ℝ) sm.contDiffAt
  have sg : ContDiffAt ℝ 1 U 0 := by
    have coords i : ContDiffAt ℝ 1 (fun z => g (S z).mass i) 0 := contDiffAt_pi.mp hg' i
    apply contDiffAt_pi.mpr
    intro i
    dsimp only [U,step,targetLogits,center]
    have co j := (contDiffAt_const (c := Real.log (p.mass j))).add ((coords j).div_const τ)
    exact ((contDiffAt_pi.mp (contDiffAt_id : ContDiffAt ℝ 1 id (0 : ι → ℝ)) i).const_smul (1-η)).add
      (((co i).sub ((ContDiffAt.sum (s := univ) (fun j _ => co j)).div_const (Fintype.card ι:ℝ))).const_smul η)
  have target0 : targetLogits p τ (g (S 0).mass)=0 := by
    rw [s0,g0]; ext i; simp [targetLogits,center,pm,sum_const,nsmul_eq_mul,n]; field_simp
    ring
  have u0 : U 0=0 := by ext i; simp [U,target0,step]
  have agree' : (fun z => (S z).mass) 0=p.mass := by change (S 0).mass=p.mass; rw [s0]
  have tend : Tendsto (fun z => (S z).mass) (𝓝 0) (𝓝 p.mass) := agree' ▸ sm.continuous.continuousAt
  let φ := euclideanScores (ι := ι)
  have near : F =ᶠ[𝓝 0] (φ ∘ U ∘ φ.symm) := by
    have near₀ : ∀ᶠ z in 𝓝 (0 : ι → ℝ),g (S z).mass = score (S z) :=
      (tend.eventually agree).mono fun z h => h _ rfl
    have tφ : Tendsto φ.symm (𝓝 0) (𝓝 0) := φ.symm.map_zero ▸ φ.symm.continuousAt
    filter_upwards [tφ.eventually near₀] with x hx
    change φ (step η (targetLogits p τ (score (S (φ.symm x)))) _) = φ (step η (targetLogits p τ (g (S (φ.symm x)).mass)) _)
    rw [hx]
  have dU := (sg.differentiableAt (by norm_num)).hasFDerivAt
  constructor
  · rw [near.eq_of_nhds]; simp [u0]
  · have comp := φ.toContinuousLinearMap.hasFDerivAt.comp (0 : Scores ι)
      ((show HasFDerivAt U (fderiv ℝ U 0) (φ.symm 0) by simpa using dU).comp 0 φ.symm.toContinuousLinearMap.hasFDerivAt)
    apply (comp.congr_of_eventuallyEq near).congr_fderiv
    ext x i
    let y := φ.symm x
    let path := fun t : ℝ => t • y
    have dy : HasDerivAt path y 0 := by simpa [path] using (hasDerivAt_id (0:ℝ)).smul_const y
    have path0 : path 0=0 := zero_smul ..
    let mean := (∑ j,y j)/n
    let d := fun j => (1-ε)/n*(y j-mean)
    have dcoord j : HasDerivAt (fun t => path t j) (y j) 0 := hasDerivAt_pi.mp dy j
    have dz := HasDerivAt.fun_sum (u := univ) fun j _ => (dcoord j).exp
    have dzero : (∑ j,Real.exp (path 0 j))=n := by simp [path0,n]
    have dp j : HasDerivAt (fun t => (softmax (path t)).mass j) ((y j-mean)/n) 0 := by
      convert ((dcoord j).exp.div dz (dzero ▸ hn)) using 1
      change (y j-mean)/n = (Real.exp (path 0 j)*y j*(∑ k,Real.exp (path 0 k))-
        Real.exp (path 0 j)*(∑ k,Real.exp (path 0 k)*y k))/(∑ k,Real.exp (path 0 k))^2
      rw [dzero]; simp [path0,mean]; field_simp
    have ds : HasDerivAt (fun t => (S (path t)).mass) d 0 := hasDerivAt_pi.mpr fun j => by
      convert ((dp j).const_mul (1-ε)).add_const (ε*p.mass j) using 1; dsimp [d]; ring
    have at0 : (S (path 0)).mass=p.mass := by rw [path0,s0]
    let v := fderiv ℝ g p.mass d
    have dg : HasDerivAt (fun t => g (S (path t)).mass) v 0 := (show HasFDerivAt g (fderiv ℝ g p.mass) (S (path 0)).mass by
      rw [at0]; exact (hg.differentiableAt (by norm_num)).hasFDerivAt).comp_hasDerivAt (0:ℝ) ds
    have coords j := (hasDerivAt_const (0:ℝ) (Real.log (p.mass j))).add ((hasDerivAt_pi.mp dg j).div_const τ)
    have avg := (HasDerivAt.fun_sum (u := univ) fun j _ => coords j).div_const n
    have direct := ((dcoord i).const_mul (1-η)).add (((coords i).sub avg).const_mul η)
    have along := (show HasFDerivAt U (fderiv ℝ U 0) (path 0) by rw [path0]; exact dU).comp_hasDerivAt (0:ℝ) dy
    have eqn := (hasDerivAt_pi.mp along i).unique direct
    have ad : action A d i=(1-ε)/n*action A y i := by
      simp only [d,action,mul_left_comm (A i _) ((1-ε)/n),← mul_sum,mul_sub,sum_sub_distrib,← sum_mul,bal,zero_mul,mul_zero,sub_zero]
    have cv : center v i = (1-ε)/n*action A y i := (congrFun (Dg d) i).trans ad
    change fderiv ℝ U 0 y i=(1-η)*y i+(η*(1-ε)/(n*τ))*action A y i
    change (fderiv ℝ U 0) y i = (1-η)*y i+η*((0+v i/τ)-(∑ j,(0+v j/τ))/n) at eqn
    rw [eqn]; simp only [zero_add,← sum_div]
    change v i-(∑ j,v j)/n=_ at cv
    linear_combination (norm := ring_nf) η/τ*cv

end PreferenceLearning
