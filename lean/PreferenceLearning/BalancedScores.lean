import PreferenceLearning.BalancedFeedback
import PreferenceLearning.RlhfLocalStability

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def btScore (P : ι → ι → ℝ) (hP : Admissible P) (p : Pool ι) :=
  (weighted_ranking P hP p).exists.choose

/-- Centered score derivative at a balanced uniform pool. The extension agrees
with the manuscript's score on every sufficiently close sampling pool. -/
def BalancedScoreDerivative (A : ι → ι → ℝ) (score : Pool ι → ι → ℝ) : Prop :=
  let p : Pool ι := uniformPool
  ∃ g : (ι → ℝ) → ι → ℝ, ContDiffAt ℝ 1 g p.mass ∧ g p.mass=0 ∧
    (∀ᶠ x in 𝓝 p.mass, ∀ q : Pool ι,q.mass=x → g x=score q) ∧
    ∀ d,center (fderiv ℝ g p.mass d)=action A d

theorem balanced_score_derivatives (P : ι → ι → ℝ) (hP : Admissible P)
    (bal : ∀ i, ∑ j,(P i j-1/2)=0) :
    let A := fun i j => P i j-1/2
    BalancedScoreDerivative A (fun q => action A q.mass) ∧ BalancedScoreDerivative A (btScore P hP) := by
  intro A
  let n := (Fintype.card ι:ℝ)
  have hn : n ≠ 0 := by dsimp [n]; exact_mod_cast (Fintype.card_ne_zero : Fintype.card ι ≠ 0)
  have col i : ∑ j,A j i=0 := by
    have sk j : A j i= -A i j := by dsimp [A]; linarith [hP.reciprocal i j]
    simp only [sk,sum_neg_distrib,show (∑ j,A i j)=0 from bal i,neg_zero]
  have cent d : center (action A d)=action A d := by
    have z : ∑ i, action A d i=0 := by
      simp only [action]; rw [sum_comm]; simp only [← sum_mul,col,zero_mul,sum_const_zero]
    funext i; simp [center,z]
  let p : Pool ι := uniformPool
  have mu i : p.mass i=1/n := uniform_mass _
  have fit : IsFit P p 0 := by
    intro i
    have h := bal i
    simp only [sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul] at h
    simp [win,mu,sum_const,link,nsmul_eq_mul,← mul_sum,sub_eq_zero.mp h]
    ring
  constructor
  · let B : (ι → ℝ) →L[ℝ] (ι → ℝ) := LinearMap.toContinuousLinearMap {
      toFun := action A
      map_add' := by intro x y; ext i; simp [action,mul_add,sum_add_distrib]
      map_smul' := by intro c x; ext i; simp [action,mul_left_comm (A i _) c,← mul_sum] }
    refine ⟨B,B.contDiff.contDiffAt,?_,Eventually.of_forall (fun x q hq => hq ▸ rfl),fun d => ?_⟩
    · funext i; change action A p.mass i=0
      simp [action,mu,← sum_mul,show ∑ j,A i j=0 from bal i]
    · rw [B.fderiv]; exact cent d
  · obtain ⟨g,hg,h0,he,der⟩ := fit_tangent_equation hP p 0 fit (by simp)
    refine ⟨g,hg.of_le (by simp),h0,?_,fun d => ?_⟩
    · filter_upwards [he] with x hx q hq
      have hs := (weighted_ranking P hP q).exists.choose_spec
      exact centered_fit_unique (hx.2 q hq) hs.2.2.1 hx.1 hs.1
    · ext i
      have e := der d i
      let v := fderiv ℝ g p.mass d
      change center v i=action A d i
      have sl : linkSlope 0=1 := by norm_num [linkSlope,link]
      have l0 : link 0=1/2 := by norm_num [link]
      simp only [Pi.zero_apply,sub_self,sl,l0,one_mul,mu] at e
      have rhs : -(∑ j,d j*(1/2-P i j))=action A d i := by
        rw [← sum_neg_distrib]; apply sum_congr rfl; intros; dsimp [A]; ring
      rw [rhs] at e
      change (∑ j,1/n*(v i-v j))=action A d i at e
      rw [← e,← mul_sum,sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul]
      change v i-(∑ j,v j)/n=1/n*(n*v i-∑ j,v j)
      field_simp

end PreferenceLearning
