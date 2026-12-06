import PreferenceLearning.Sensitivity
import PreferenceLearning.Stationarity

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology ContDiff
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Centering the reward removes the common-shift kernel of the fitting equations. -/
noncomputable def fitSystem (P : ι → ι → ℝ) (x : (ι → ℝ) × (ι → ℝ)) (i : ι) : ℝ :=
  4*x.1 i*(∑ j, x.1 j*(link (x.2 i-x.2 j)-P i j)) + ∑ j, x.2 j

noncomputable def linkSlope (x : ℝ) := 1-4*(link x-1/2)^2

theorem linkSlope_pos (x : ℝ) : 0 < linkSlope x := by
  have hp : 0 < link x := by unfold link; positivity
  have hl : link x < 1 := by
    unfold link
    exact (inv_lt_one₀ (by positivity)).mpr (by linarith [Real.exp_pos (-(4*x))])
  unfold linkSlope
  nlinarith [mul_pos hp (sub_pos.mpr hl)]

omit [Nonempty ι] in
private theorem system_smooth (P : ι → ι → ℝ) : ContDiff ℝ ∞ (fitSystem P) := by
  unfold fitSystem link
  fun_prop (disch := intros; positivity)

omit [Nonempty ι] in
private theorem system_direction (P : ι → ι → ℝ) (μ r z v : ι → ℝ) (i : ι) :
    fderiv ℝ (fitSystem P) (μ,r) (z,v) i =
      4*z i*(∑ j, μ j*(link (r i-r j)-P i j)) +
      4*μ i*(∑ j, (z j*(link (r i-r j)-P i j)+μ j*(linkSlope (r i-r j)*(v i-v j))))+
      ∑ j,v j := by
  let path := fun t : ℝ => (μ,r)+t • (z,v)
  have vpath : HasDerivAt path (z,v) 0 := by simpa [path] using
    (((hasDerivAt_id (0:ℝ)).smul_const (z,v)).const_add (μ,r))
  have h0 : path 0 = (μ,r) := by simp [path]
  have hf : HasFDerivAt (fitSystem P) (fderiv ℝ (fitSystem P) (μ,r)) (path 0) := by
    rw [h0]; exact ((system_smooth P).differentiable (by simp) _).hasFDerivAt
  have comp := hasDerivAt_pi.mp (hf.comp_hasDerivAt (0:ℝ) vpath) i
  have mass (j) : HasDerivAt (fun t => (path t).1 j) (z j) 0 := by
    simpa [path] using (((hasDerivAt_id (0:ℝ)).mul_const (z j)).const_add (μ j))
  have val (j) : HasDerivAt (fun t => (path t).2 j) (v j) 0 := by
    simpa [path] using (((hasDerivAt_id (0:ℝ)).mul_const (v j)).const_add (r j))
  have row (j) := (mass j).mul (((link_derivative ((path 0).2 i-(path 0).2 j)).comp 0
    ((val i).sub (val j))).sub_const (P i j))
  have hd := (((mass i).const_mul 4).mul (HasDerivAt.fun_sum (u := univ) (fun j _ => row j))).add
    (HasDerivAt.fun_sum (u := univ) (fun j _ => val j))
  change HasDerivAt (fun t => fitSystem P (path t) i) _ 0 at hd
  have h := comp.unique hd
  simpa [h0,linkSlope,add_comm,add_left_comm,mul_comm,mul_left_comm] using h

private theorem invertible_fit_derivative (P : ι → ι → ℝ) (μ : Pool ι) (r : ι → ℝ) :
    (fderiv ℝ (fitSystem P) (μ.mass,r) ∘L ContinuousLinearMap.inr ℝ (ι → ℝ) (ι → ℝ)).IsInvertible := by
  let J := fderiv ℝ (fitSystem P) (μ.mass,r) ∘L ContinuousLinearMap.inr ℝ (ι → ℝ) (ι → ℝ)
  have inj : Function.Injective J.toLinearMap := by
    apply (injective_iff_map_eq_zero J.toLinearMap).mpr
    intro v hv
    let w := fun i j => 4*μ.mass i*μ.mass j*linkSlope (r i-r j)
    have wp i j : 0 < w i j := by dsimp [w]; positivity [μ.positive i,μ.positive j,linkSlope_pos (r i-r j)]
    have eqn i : (∑ j, w i j*(v i-v j)) + ∑ j, v j = 0 := by
      have h := system_direction P μ.mass r 0 v i
      have he : fderiv ℝ (fitSystem P) (μ.mass,r) (0,v) i = 0 := congrFun hv i
      rw [he] at h
      simp only [Pi.zero_apply,mul_zero,zero_mul,zero_add] at h
      simpa only [w,mul_assoc,← mul_sum] using h.symm
    classical
    obtain ⟨a,_,ha⟩ := exists_max_image univ v univ_nonempty
    obtain ⟨b,_,hb⟩ := exists_min_image univ v univ_nonempty
    have plus j : 0 ≤ w a j*(v a-v j) := mul_nonneg (wp _ _).le (sub_nonneg.mpr (ha j (mem_univ _)))
    have minus j : w b j*(v b-v j) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (wp _ _).le (sub_nonpos.mpr (hb j (mem_univ _)))
    have hsum : ∑ j, v j = 0 := by
      linarith [eqn a,eqn b,sum_nonneg (s := univ) (fun j _ => plus j),sum_nonpos (s := univ) (fun j _ => minus j)]
    have all j : v j = v a := by
      have zero := eqn a
      rw [hsum,add_zero] at zero
      have hh := (sum_eq_zero_iff_of_nonneg (fun j _ => plus j)).mp zero j (mem_univ _)
      exact (sub_eq_zero.mp ((mul_eq_zero.mp hh).resolve_left (wp _ _).ne')).symm
    have hs : (Fintype.card ι:ℝ)*v a=0 := by simpa [all,sum_const,nsmul_eq_mul] using hsum
    have va := (mul_eq_zero.mp hs).resolve_left (by exact_mod_cast Fintype.card_ne_zero)
    exact funext fun j => (all j).trans va
  exact ⟨(LinearEquiv.ofBijective J.toLinearMap ⟨inj,LinearMap.injective_iff_surjective.mp inj⟩).toContinuousLinearEquiv,rfl⟩


private theorem centered_of_system_zero {P : ι → ι → ℝ} (hP : Admissible P) (x r : ι → ℝ)
    (he : fitSystem P (x,r) = 0) : ∑ j, r j = 0 := by
  let T := fun i j => link (r i-r j)-P i j
  have hsk i j : T j i = -T i j := by
    dsimp [T]; rw [show r j-r i = -(r i-r j) by ring,link_neg]; linarith [hP.reciprocal i j]
  have e i : 4*(x i*action T x i)+(∑ j,r j) = 0 := by
    convert congrFun he i using 1
    simp only [fitSystem,action,T,mul_assoc,mul_comm (x _) (link _-_)]
  have sumE := sum_congr (s₁ := univ) rfl (fun i _ => e i)
  simp only [sum_add_distrib,← mul_sum,skew_quadratic T hsk,sum_const,card_univ,
    nsmul_eq_mul,mul_zero,zero_add] at sumE
  exact (mul_eq_zero.mp sumE).resolve_left (by exact_mod_cast Fintype.card_ne_zero)

omit [Nonempty ι] in
private theorem system_zero {P : ι → ι → ℝ} {μ : Pool ι} {r : ι → ℝ}
    (hr : IsFit P μ r) (hc : ∑ i,r i = 0) : fitSystem P (μ.mass,r) = 0 := by
  funext i
  simp [fitSystem,hc,mul_sub,sum_sub_distrib,hr i,win]

/-- Each interior centered fit has a smooth extension to an ambient neighborhood.
Its derivative is minus the inverse reward Hessian applied to the pool perturbation.
Adding the centering equation to the Hessian makes the inverse act on the ambient
space and agrees with the original Hessian on centered directions. -/
theorem fit_smooth_implicit {P : ι → ι → ℝ} (hP : Admissible P) (μ : Pool ι) (r : ι → ℝ)
    (hr : IsFit P μ r) (hc : ∑ i,r i=0) :
    let J := fderiv ℝ (fitSystem P) (μ.mass,r) ∘L ContinuousLinearMap.inr ℝ (ι → ℝ) (ι → ℝ)
    ∃ g : (ι → ℝ) → ι → ℝ, ContDiffAt ℝ ∞ g μ.mass ∧ g μ.mass = r ∧
      (∀ᶠ x in 𝓝 μ.mass, (∑ j,g x j)=0 ∧ ∀ ν : Pool ι, ν.mass=x → IsFit P ν (g x)) ∧
      ∀ z : ι → ℝ, fderiv ℝ g μ.mass z =
        -J.inverse (fun i => 4*μ.mass i*∑ j, z j*(link (r i-r j)-P i j)) := by
  intro J
  let H := (system_smooth P).contDiffAt (x := (μ.mass,r))
  have inv := invertible_fit_derivative P μ r
  let g := H.implicitFunction (by simp) inv
  have zero := system_zero hr hc
  refine ⟨g,H.contDiffAt_implicitFunction (by simp) inv,H.implicitFunction_apply_self (by simp) inv,?_,?_⟩
  · filter_upwards [H.eventually_apply_implicitFunction (by simp) inv] with x hx
    have eqn : fitSystem P (x,g x) = 0 := hx.trans zero
    have cent := centered_of_system_zero hP x (g x) eqn
    refine ⟨cent,fun ν hν i => ?_⟩
    subst x
    have hi := congrFun eqn i
    simp only [fitSystem,cent,add_zero,Pi.zero_apply,mul_sub,sum_sub_distrib] at hi
    rw [← mul_sub] at hi
    exact sub_eq_zero.mp ((mul_eq_zero.mp hi).resolve_left (mul_pos (by norm_num : (0:ℝ)<4) (ν.positive i)).ne')
  · intro z
    have hder := (H.hasStrictFDerivAt_implicitFunction (by simp) inv).hasFDerivAt.fderiv
    change fderiv ℝ g μ.mass = _ at hder
    rw [hder]
    change -J.inverse (fderiv ℝ (fitSystem P) (μ.mass,r) (z,0)) = _
    congr 2
    funext i
    have rz : ∑ j, μ.mass j*(link (r i-r j)-P i j)=0 := by simp [mul_sub,sum_sub_distrib,hr i,win]
    simp [system_direction,rz]


/-- Differentiate the score equations at an interior pool. -/
theorem fit_tangent_equation {P : ι → ι → ℝ} (hP : Admissible P) (μ : Pool ι) (r : ι → ℝ)
    (hr : IsFit P μ r) (hc : ∑ i,r i=0) :
    ∃ g : (ι → ℝ) → ι → ℝ, ContDiffAt ℝ ∞ g μ.mass ∧ g μ.mass = r ∧
      (∀ᶠ x in 𝓝 μ.mass, (∑ j,g x j)=0 ∧ ∀ ν : Pool ι, ν.mass=x → IsFit P ν (g x)) ∧

      ∀ z : ι → ℝ, let v := fderiv ℝ g μ.mass z
        ∀ i, ∑ j, μ.mass j*(linkSlope (r i-r j)*(v i-v j)) = -(∑ j, z j*(link (r i-r j)-P i j)) := by
  obtain ⟨g,hg,hgr,he,hder⟩ := fit_smooth_implicit hP μ r hr hc
  refine ⟨g,hg,hgr,he,fun z => ?_⟩
  let v := fderiv ℝ g μ.mass z
  let T := fun i j => link (r i-r j)-P i j
  let J := fderiv ℝ (fitSystem P) (μ.mass,r) ∘L ContinuousLinearMap.inr ℝ (ι → ℝ) (ι → ℝ)
  have inv : J.IsInvertible := invertible_fit_derivative P μ r
  let path := fun t : ℝ => μ.mass+t • z
  have dh : HasDerivAt path z 0 := by simpa [path] using (((hasDerivAt_id (0:ℝ)).smul_const z).const_add μ.mass)
  have h0 : path 0 = μ.mass := by simp [path]
  have df : HasFDerivAt g (fderiv ℝ g μ.mass) (path 0) := by rw [h0]; exact (hg.differentiableAt (by simp)).hasFDerivAt
  have dv : HasDerivAt (g ∘ path) v 0 := df.comp_hasDerivAt (0:ℝ) dh
  have sumv : ∑ j,v j = 0 := by
    have ds := HasDerivAt.fun_sum (u := univ) (fun j _ => hasDerivAt_pi.mp dv j)
    have con : Tendsto path (𝓝 0) (𝓝 μ.mass) := h0 ▸ dh.continuousAt
    have ez : (fun t => ∑ j,g (path t) j) =ᶠ[𝓝 0] fun _ => 0 := (con.eventually he).mono fun _ hh => hh.1
    exact ds.unique ((hasDerivAt_const (0:ℝ) (0:ℝ)).congr_of_eventuallyEq ez)
  have eqn (i) : ∑ j, μ.mass j*(linkSlope (r i-r j)*(v i-v j)) = -(∑ j, z j*T i j) := by
    have jv : J v = -(fun i => 4*μ.mass i*∑ j, z j*T i j) := by
      dsimp only [v]; rw [hder]; change J (-J.inverse _) = _
      rw [map_neg, inv.self_apply_inverse]
    have h := congrFun jv i
    change fderiv ℝ (fitSystem P) (μ.mass,r) (0,v) i = -(4*μ.mass i*∑ j,z j*T i j) at h
    simp only [system_direction,Pi.zero_apply,zero_mul,mul_zero,zero_add,sumv,add_zero] at h
    apply mul_left_cancel₀ (mul_pos (by norm_num : (0:ℝ)<4) (μ.positive i)).ne'
    simpa only [mul_neg] using h
  exact eqn

/-- The differential of the actual centered fit obeys the paper's pointwise
oscillation bound, using slopes and residuals only at the given pool. -/
theorem fit_derivative_oscillation {P : ι → ι → ℝ} (hP : Admissible P) (μ : Pool ι) (r : ι → ℝ)
    (hr : IsFit P μ r) (hc : ∑ i,r i=0) :
    ∃ g : (ι → ℝ) → ι → ℝ, ContDiffAt ℝ ∞ g μ.mass ∧ g μ.mass = r ∧
      (∀ᶠ x in 𝓝 μ.mass, (∑ j,g x j)=0 ∧ ∀ ν : Pool ι, ν.mass=x → IsFit P ν (g x)) ∧
      ∀ (z : ι → ℝ) (L m : ℝ), 0 < m → (∀ i j, |link (r i-r j)-P i j| ≤ L) →
        (∀ i j, m ≤ linkSlope (r i-r j)) → ∀ a b,
          |fderiv ℝ g μ.mass z a-fderiv ℝ g μ.mass z b| ≤ 2*L/m * ∑ j, |z j| := by
  obtain ⟨g,hg,hgr,he,hd⟩ := fit_tangent_equation hP μ r hr hc
  refine ⟨g,hg,hgr,he,fun z L m hm hL hsl => ?_⟩
  let v := fderiv ℝ g μ.mass z
  let T := fun i j => link (r i-r j)-P i j
  have eqn (i) : ∑ j, μ.mass j*(linkSlope (r i-r j)*(v i-v j)) = -(∑ j, z j*T i j) := hd z i
  let avg := ∑ j, μ.mass j*v j
  have extremum (i : ι) (a : ℝ) (ha : |a|=1) (hmax : ∀ j, 0 ≤ a*(v i-v j)) :
      m*(a*(v i-avg)) ≤ L*∑ j, |z j| := by
    calc
      _ = ∑ j, μ.mass j*(m*(a*(v i-v j))) := by
        simp only [avg,mul_sub,sum_sub_distrib,mul_left_comm (μ.mass _) m,
          mul_left_comm (μ.mass _) a,← mul_sum,← sum_mul,μ.total,one_mul]
      _ ≤ ∑ j, μ.mass j*(a*(linkSlope (r i-r j)*(v i-v j))) := by
        apply sum_le_sum
        intro j _
        apply mul_le_mul_of_nonneg_left _ (μ.positive j).le
        linarith only [mul_le_mul_of_nonneg_right (hsl i j) (hmax j)]
      _ = a*(-(∑ j, z j*T i j)) := by rw [← eqn]; simp only [mul_sum,mul_left_comm]
      _ ≤ _ := by
        apply (le_abs_self _).trans
        rw [abs_mul,ha,one_mul,abs_neg,mul_sum]
        apply (abs_sum_le_sum_abs _ _).trans
        exact sum_le_sum fun j _ => by rw [abs_mul,mul_comm L]; exact mul_le_mul_of_nonneg_left (hL i j) (abs_nonneg _)
  classical
  obtain ⟨i,_,hi⟩ := exists_max_image univ v univ_nonempty
  obtain ⟨j,_,hj⟩ := exists_min_image univ v univ_nonempty
  have plus := extremum i 1 (by norm_num) (fun k => by linarith [hi k (mem_univ _)])
  have minus := extremum j (-1) (by norm_num) (fun k => by linarith [hj k (mem_univ _)])
  have ub a b : v a-v b ≤ 2*L/m * ∑ j, |z j| := by
    rw [div_mul_eq_mul_div,le_div_iff₀ hm]
    nlinarith [mul_le_mul_of_nonneg_right (hi a (mem_univ _)) hm.le,mul_le_mul_of_nonneg_right (hj b (mem_univ _)) hm.le]
  exact fun a b => abs_le.mpr ⟨by linarith [ub b a],ub a b⟩

end PreferenceLearning
