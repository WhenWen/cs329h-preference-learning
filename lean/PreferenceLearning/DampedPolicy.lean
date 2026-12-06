import PreferenceLearning.DpoLocalStability
import PreferenceLearning.Stability

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology
variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def dampedPolicy (Q : Pool ι → Pool ι) (η : ℝ) (p : Pool ι) : Pool ι :=
  softmax (step η (fun i => Real.log ((Q p).mass i)) (fun i => Real.log (p.mass i)))

/-- Geometric interpolation of the policies is the manuscript's damped step
between their logit representatives. -/
theorem damped_policy_logits (Q : Pool ι → Pool ι) (η : ℝ) (x y : ι → ℝ)
    (he : Q (softmax x)=softmax y) : dampedPolicy Q η (softmax x) = softmax (step η y x) := by
  apply Pool.ext
  let Z := fun z : ι → ℝ => Real.log (∑ i,Real.exp (z i))
  have logp z i : Real.log ((softmax z).mass i)=z i-Z z := by
    simp [softmax,Z,Real.log_div,(Real.exp_pos _).ne',(sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne']
  let C := (1-η)*Z x+η*Z y
  have e i : step η (fun i => Real.log ((softmax y).mass i)) (fun i => Real.log ((softmax x).mass i)) i=
      step η y x i-C := by simp [step,logp,C]; ring
  unfold dampedPolicy; rw [he]
  funext i
  change Real.exp (step η _ _ i)/(∑ j, Real.exp (step η (fun k => Real.log ((softmax y).mass k)) (fun k => Real.log ((softmax x).mass k)) j)) = _
  simp only [e,Real.exp_sub,← sum_div,div_div_div_cancel_right₀ (Real.exp_ne_zero C)]
  rfl

/-- Local linear model of the damped update in probability coordinates, including
the normalizing derivative. -/
theorem damped_policy_derivative (p : Pool ι) (Q : (ι → ℝ) → ι → ℝ) (η : ℝ)
    (hq : DifferentiableAt ℝ Q p.mass) (hp : Q p.mass=p.mass) :
    let U := fun x => (softmax (step η (fun i => Real.log (Q x i)) (fun i => Real.log (x i)))).mass
    DifferentiableAt ℝ U p.mass ∧ U p.mass=p.mass ∧ ∀ d,
      let v := fderiv ℝ Q p.mass d
      let a := fun i => (1-η)*d i+η*v i
      fderiv ℝ U p.mass d = fun i => a i-p.mass i*(∑ j,a j) := by
  intro U
  have ds (i) : DifferentiableAt ℝ (fun x : ι → ℝ => step η (fun i => Real.log (Q x i)) (fun i => Real.log (x i)) i) p.mass := by
    have hQi : DifferentiableAt ℝ (fun x => Q x i) p.mass := (differentiableAt_pi.mp hq) i
    unfold step
    exact ((differentiableAt_apply i p.mass).log (p.positive i).ne').const_mul (1-η) |>.add
      (((hQi.log (by rw [hp]; exact (p.positive i).ne'))).const_mul η)
  let S := fun x : ι → ℝ => step η (fun i => Real.log (Q x i)) (fun i => Real.log (x i))
  have hs i : S p.mass i=Real.log (p.mass i) := by simp [S,step,hp]; ring
  have Z : ∑ i,Real.exp (S p.mass i)=1 := by simpa [hs,Real.exp_log (p.positive _)] using p.total
  have den : DifferentiableAt ℝ (fun x => ∑ j,Real.exp (S x j)) p.mass :=
    DifferentiableAt.fun_sum (u := univ) (fun j _ => (ds j).exp)
  have du : DifferentiableAt ℝ U p.mass := by
    apply differentiableAt_pi.mpr
    intro i
    change DifferentiableAt ℝ ((fun x => Real.exp (S x i))/(fun x => ∑ j,Real.exp (S x j))) p.mass
    have numerator : DifferentiableAt ℝ (fun x : ι → ℝ => Real.exp (S x i)) p.mass := (ds i).exp
    rw [div_eq_mul_inv]
    exact numerator.mul (den.inv (by change (∑ j,Real.exp (S p.mass j)) ≠ 0; rw [Z]; norm_num))
  refine ⟨du,?_,fun d => ?_⟩
  · funext i
    change Real.exp (S p.mass i)/(∑ j,Real.exp (S p.mass j))=p.mass i
    rw [Z,hs,Real.exp_log (p.positive _),div_one]
  intro v a
  let path := fun t : ℝ => p.mass+t • d
  have dp : HasDerivAt path d 0 := by simpa [path] using (((hasDerivAt_id (0:ℝ)).smul_const d).const_add p.mass)
  have path0 : path 0=p.mass := by simp [path]
  have dQ : HasDerivAt (Q ∘ path) v 0 :=
    (show HasFDerivAt Q (fderiv ℝ Q p.mass) (path 0) by rw [path0]; exact hq.hasFDerivAt).comp_hasDerivAt (0:ℝ) dp
  have deriv i : HasDerivAt (fun t => Real.exp (S (path t) i)) (a i) 0 := by
    have dpi := hasDerivAt_pi.mp dp i
    have dqi := hasDerivAt_pi.mp dQ i
    have nz : path 0 i ≠ 0 := path0 ▸ (p.positive i).ne'
    have nq : (Q ∘ path) 0 i ≠ 0 := by simp [path0,hp,(p.positive i).ne']
    convert ((((dpi.log nz).const_mul (1-η)).add ((dqi.log nq).const_mul η)).exp) using 1
    change a i=Real.exp (S (path 0) i)*((1-η)*(d i/path 0 i)+η*(v i/Q (path 0) i))
    rw [path0,hs,Real.exp_log (p.positive _),hp]; dsimp [a]; field_simp [(p.positive i).ne']
  have dz := HasDerivAt.fun_sum (u := univ) (fun i _ => deriv i)
  have dU := (show HasFDerivAt U (fderiv ℝ U p.mass) (path 0) by rw [path0]; exact du.hasFDerivAt).comp_hasDerivAt (0:ℝ) dp
  funext i
  have z0 : (∑ j,Real.exp (S (path 0) j)) ≠ 0 := by rw [path0,Z]; norm_num
  have eqn := (hasDerivAt_pi.mp dU i).unique ((deriv i).div dz z0)
  change fderiv ℝ U p.mass d i=(a i*(∑ j,Real.exp (S (path 0) j))-Real.exp (S (path 0) i)*(∑ j,a j))/(∑ j,Real.exp (S (path 0) j))^2 at eqn
  simpa only [path0,Z,hs,Real.exp_log (p.positive _),p.total,one_pow,div_one,mul_one] using eqn


/-- Local exponential stability in policy mass, with a single geometric rate
and prefactor for all nearby positive initial policies. -/
def LocallyGeometric (F : Pool ι → Pool ι) (p : Pool ι) : Prop :=
  F p=p ∧ ∃ δ > 0, ∃ C > 0, ∃ c ∈ Ioo (0:ℝ) 1, ∀ q : Pool ι, ‖q.mass-p.mass‖ < δ →
    ∀ n : ℕ, ‖((F^[n] q).mass)-p.mass‖ ≤ C*c^n*‖q.mass-p.mass‖

theorem small_damped_steps {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (p : Pool ι) (Q : Pool ι → Pool ι) (A : (ι → ℝ) → ι → ℝ)
    (hA : DifferentiableAt ℝ A p.mass) (Ap : A p.mass=p.mass)
    (agree : ∀ᶠ x in 𝓝 p.mass,∀ q : Pool ι,q.mass=x → A x=(Q q).mass)
    (mass : ∀ x,∑ i,A x i=1) (L : (ι → ℝ) →L[ℝ] E) (inj : Function.Injective L)
    (sk : ∀ d : ι → ℝ,(∑ i,d i)=0 → inner ℝ (L d) (L (fderiv ℝ A p.mass d))=0) :
    ∃ η₀ > 0, ∀ η ∈ Ioo (0:ℝ) η₀, LocallyGeometric (dampedPolicy Q η) p := by
  obtain ⟨K,hK,anti⟩ := L.toLinearMap.injective_iff_antilipschitz.mp inj
  have hk : 0 < (K:ℝ) := hK
  have lo d : ‖d‖ ≤ (K:ℝ)*‖L d‖ := by simpa using anti.le_mul_dist d 0
  let B := ‖L‖+1
  have hb : 0 < B := by dsimp [B]; positivity
  have hi d : ‖L d‖ ≤ B*‖d‖ := (L.le_opNorm d).trans (by dsimp [B]; nlinarith [norm_nonneg d])
  let J := fderiv ℝ A p.mass
  let M := B*‖J‖*(K:ℝ)
  have bound d : ‖L (J d)‖ ≤ M*‖L d‖ := calc
    _ ≤ B*‖J d‖ := hi _
    _ ≤ B*(‖J‖*‖d‖) := by gcongr; exact J.le_opNorm _
    _ ≤ B*(‖J‖*((K:ℝ)*‖L d‖)) := by gcongr; exact lo _
    _ = _ := by dsimp [M]; ring
  let η₀ := 2/(1+M^2)
  refine ⟨η₀,by dsimp [η₀]; positivity,fun η hη => ?_⟩
  let U := fun x => (softmax (step η (fun i => Real.log (A x i)) (fun i => Real.log (x i)))).mass
  obtain ⟨du,up,formula⟩ := damped_policy_derivative p A η hA Ap
  let c := Real.sqrt ((1-η)^2+(η*M)^2)
  have cs : c^2=(1-η)^2+(η*M)^2 := Real.sq_sqrt (by positivity)
  have cp : 0 ≤ c := Real.sqrt_nonneg _
  have clt : c < 1 := by
    have h := (damped_mode_threshold (ω := M) hη.1).mpr hη.2
    nlinarith
  have sumJ (d) : ∑ i,J d i=0 := by
    let f := fun t : ℝ => p.mass+t • d
    have fd : HasDerivAt f d 0 := by simpa [f] using (((hasDerivAt_id (0:ℝ)).smul_const d).const_add p.mass)
    have dq : HasDerivAt (A ∘ f) (J d) 0 := (show HasFDerivAt A J (f 0) by simpa [f,J] using hA.hasFDerivAt).comp_hasDerivAt (0:ℝ) fd
    have dx := HasDerivAt.fun_sum (u := univ) (fun i _ => hasDerivAt_pi.mp dq i)
    exact dx.unique (by simpa [Function.comp_def,mass] using hasDerivAt_const (0:ℝ) (1:ℝ))
  have linear (d) (hd : ∑ i,d i=0) : ‖L (fderiv ℝ U p.mass d)‖ ≤ c*‖L d‖ := by
    have eqn : fderiv ℝ U p.mass d=(1-η) • d+η • J d := by
      rw [formula d]; funext i
      simp [J,sum_add_distrib,← mul_sum,hd,show (∑ j,fderiv ℝ A p.mass d j)=0 from sumJ d]
    have sq : ‖L (fderiv ℝ U p.mass d)‖^2 ≤ (c*‖L d‖)^2 := by
      rw [eqn,map_add,map_smul,map_smul,norm_add_sq_real,real_inner_smul_left,real_inner_smul_right,sk d hd,
        norm_smul,norm_smul,Real.norm_eq_abs,Real.norm_eq_abs,mul_pow,mul_pow,mul_pow,sq_abs,sq_abs,cs]
      have h := bound d
      nlinarith only [mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith [norm_nonneg (L (J d))]) h) (sq_nonneg η)]
    exact le_of_sq_le_sq sq (mul_nonneg cp (norm_nonneg _))
  let c' := (1+c)/2
  have hc' : c' ∈ Ioo (0:ℝ) 1 := ⟨by dsimp [c']; linarith,by dsimp [c']; linarith⟩
  let e := (1-c)/(2*B*(K:ℝ))
  have he : 0 < e := div_pos (sub_pos.mpr clt) (by positivity)
  have small := du.hasFDerivAt.isLittleO.bound he
  obtain ⟨R,hR,hr⟩ := Metric.eventually_nhds_iff.mp (agree.and small)
  let F := dampedPolicy Q η
  have stepBound q (hq : ‖q.mass-p.mass‖ < R) : ‖L ((F q).mass-p.mass)‖ ≤ c'*‖L (q.mass-p.mass)‖ := by
    obtain ⟨ha,rem⟩ := hr (by rwa [dist_eq_norm])
    let d := q.mass-p.mass
    have cent : ∑ i,d i=0 := by simp [d,sum_sub_distrib,q.total,p.total]
    let Jη := fderiv ℝ U p.mass
    have Eq : U q.mass=(F q).mass := by simp only [U,F,dampedPolicy,ha q rfl]
    change ‖U q.mass-U p.mass-Jη d‖ ≤ e*‖d‖ at rem
    rw [Eq,show U p.mass=p.mass from up] at rem
    have rem' := rem
    have algebra : L ((F q).mass-p.mass)=L (Jη d)+L ((F q).mass-p.mass-Jη d) := by rw [← map_add]; congr 1; abel
    rw [algebra]
    calc _ ≤ ‖L (Jη d)‖+‖L ((F q).mass-p.mass-Jη d)‖ := norm_add_le ..
         _ ≤ c*‖L d‖+B*(e*‖d‖) := by gcongr; exact linear d cent; exact (hi _).trans (by gcongr)
         _ ≤ c*‖L d‖+B*(e*((K:ℝ)*‖L d‖)) := by gcongr; exact lo _
         _ = _ := by dsimp [c',e]; field_simp; ring
  have fixed : F p=p := by
    have b := stepBound p (by simpa using hR)
    simp only [sub_self,map_zero,norm_zero,mul_zero,norm_le_zero_iff] at b
    apply Pool.ext
    exact sub_eq_zero.mp (inj (b.trans L.map_zero.symm))
  refine ⟨fixed,R/((K:ℝ)*B),div_pos hR (mul_pos hk hb),(K:ℝ)*B,mul_pos hk hb,c',hc',fun q hq n => ?_⟩
  have init : (K:ℝ)*‖L (q.mass-p.mass)‖ < R := by
    have h := (lt_div_iff₀ (mul_pos hk hb)).mp hq
    nlinarith only [h,mul_le_mul_of_nonneg_left (hi (q.mass-p.mass)) hk.le]
  have iter (k : ℕ) : ‖L ((F^[k] q).mass-p.mass)‖ ≤ c'^k*‖L (q.mass-p.mass)‖ := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply',pow_succ']
      have h := (lo ((F^[k] q).mass-p.mass)).trans (mul_le_mul_of_nonneg_left ih hk.le)
      have pw := pow_le_one₀ hc'.1.le hc'.2.le (n := k)
      have close : ‖(F^[k] q).mass-p.mass‖ < R := by
        nlinarith only [h,init,mul_le_mul_of_nonneg_right pw (mul_nonneg hk.le (norm_nonneg (L (q.mass-p.mass))))]
      exact (stepBound _ close).trans (by rw [mul_assoc]; gcongr)
  calc _ ≤ (K:ℝ)*‖L ((F^[n] q).mass-p.mass)‖ := lo _
       _ ≤ (K:ℝ)*(c'^n*(B*‖q.mass-p.mass‖)) := by gcongr; exact (iter n).trans (by gcongr; exact hi _)
       _ = _ := by ring

end PreferenceLearning
