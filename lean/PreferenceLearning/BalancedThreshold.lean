import PreferenceLearning.OscillatorInstability
import PreferenceLearning.BalancedFeedback
import PreferenceLearning.RlhfLocalStability

namespace PreferenceLearning
open Set Filter Metric Finset
open scoped Topology

section Oscillator
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Energy for the policy velocity and policy logits. -/
noncomputable def balancedEnergy (u : ℝ) (p y : E) : ℝ :=
  ‖p‖^2/2 + ‖p+(u+1) • y‖^2/2 + u*‖y‖^2

/-- At the exact stability threshold the dissipative part of the quadratic
energy derivative dominates skew feedback and the nonlinear Taylor remainder. -/
theorem balanced_oscillator_decay {u κ : ℝ} (hu : 0 < u) (hk : 0 ≤ κ)
    (gap : κ^2 < u*(u+1)^2) (B : E → E) (skew : ∀ y, inner ℝ y (B y)=0)
    (bound : ∀ y, ‖B y‖ ≤ κ*‖y‖) (D : Set (E × E)) (e : E × E → E)
    (rem : ∀ η > 0, ∃ R > 0, ∀ z ∈ D, ‖z‖ < R → ‖e z‖ ≤ η*‖z‖) :
    ∃ δ > 0, ∃ rate > 0, ∀ p y : ℝ → E,
      (∀ t ≥ 0, (p t,y t) ∈ D) →
      (∀ t ≥ 0, HasDerivAt p (-(u+1) • p t-u • y t+B (y t)+e (p t,y t)) t) →
      (∀ t ≥ 0, HasDerivAt y (p t) t) →
      balancedEnergy u (p 0) (y 0) < δ →
      ∀ t ≥ 0, balancedEnergy u (p t) (y t) ≤
        Real.exp (-rate*t)*balancedEnergy u (p 0) (y 0) := by
  let s := u+1
  let w := Real.sqrt u
  have hs : 0 < s := by dsimp [s]; linarith
  have hw : 0 < w := Real.sqrt_pos.2 hu
  have hw2 : w^2=u := Real.sq_sqrt hu.le
  have hgap : κ < s*w := by
    have eq : (s*w)^2 = u*(u+1)^2 := by rw [mul_pow,hw2]; dsimp [s]; ring
    nlinarith only [eq,gap,mul_pos hs hw,hk]
  let g := s-κ/w
  have hg : 0 < g := sub_pos.mpr ((div_lt_iff₀ hw).mpr hgap)
  let m := min 1 u
  have hm : 0 < m := lt_min one_pos hu
  let C := 2+s^2+u
  have hC : 0 < C := by dsimp [C]; positivity
  let η := g*m/(2*(2+s))
  have hη : 0 < η := by dsimp [η]; positivity
  obtain ⟨R,hR,hrem⟩ := rem η hη
  let δ := min (1/2:ℝ) u * R^2
  have hδ : 0 < δ := mul_pos (lt_min (by norm_num) hu) (sq_pos_of_pos hR)
  let rate := g*m/(2*C)
  have hr : 0 < rate := by dsimp [rate]; positivity
  let V := balancedEnergy (E := E) u
  have close (p y : E) (inV : V p y < δ) : ‖(p,y)‖ < R := by
    change max _ _ < _
    have pBd : min (1/2:ℝ) u * ‖p‖^2 < δ := by
      apply lt_of_le_of_lt _ inV
      dsimp [V,balancedEnergy]
      nlinarith [mul_le_mul_of_nonneg_right (min_le_left (1/2:ℝ) u) (sq_nonneg ‖p‖),
        sq_nonneg ‖p+(u+1) • y‖,mul_nonneg hu.le (sq_nonneg ‖y‖)]
    have yBd : min (1/2:ℝ) u * ‖y‖^2 < δ := by
      apply lt_of_le_of_lt _ inV
      dsimp [V,balancedEnergy]
      nlinarith [mul_le_mul_of_nonneg_right (min_le_right (1/2:ℝ) u) (sq_nonneg ‖y‖),
        sq_nonneg ‖p+(u+1) • y‖,sq_nonneg ‖p‖]
    have sm : 0 < min (1/2:ℝ) u := lt_min (by norm_num) hu
    exact max_lt (by nlinarith [lt_of_mul_lt_mul_left pBd sm.le,norm_nonneg p])
      (by nlinarith [lt_of_mul_lt_mul_left yBd sm.le,norm_nonneg y])
  let V' := fun p y : E => -s*(‖p‖^2+u*‖y‖^2)+2*inner ℝ p (B y)
                           +2*inner ℝ p (e (p,y))+s*inner ℝ y (e (p,y))
  have diss (p y : E) (adm : (p,y) ∈ D) (small : V p y ≤ δ/2) : V' p y ≤ -rate*V p y := by
    let a := ‖p‖
    let b := ‖y‖
    have clip := close p y (small.trans_lt (half_lt_self hδ))
    have hErr := hrem _ adm clip
    have cross := (real_inner_le_norm p (B y)).trans (mul_le_mul_of_nonneg_left (bound y) (norm_nonneg p))
    have sharp : 2*inner ℝ p (B y) ≤ (κ/w)*(a^2+u*b^2) := by
      have k : 0 ≤ κ/w := div_nonneg hk hw.le
      have kw : (κ/w)*w=κ := div_mul_cancel₀ _ hw.ne'
      change _ ≤ a*(κ*b) at cross
      nlinarith only [cross,mul_nonneg k (sq_nonneg (a-w*b)),
        congrArg (fun v => 2*a*b*v) kw, congrArg (fun v => κ/w*b^2*v) hw2]
    have err (v : E) (hv : ‖v‖ ≤ max a b) : inner ℝ v (e (p,y)) ≤ η*(a^2+b^2) := by
      have h := (real_inner_le_norm v _).trans (mul_le_mul_of_nonneg_left hErr (norm_nonneg _))
      have hmax : (max a b)^2 ≤ a^2+b^2 := by
        rcases le_total a b with h|h
        · rw [max_eq_right h]; linarith [sq_nonneg a]
        · rw [max_eq_left h]; linarith [sq_nonneg b]
      have hh := mul_le_mul_of_nonneg_right hv (mul_nonneg hη.le (norm_nonneg (p,y)))
      change _ ≤ max a b*(η*max a b) at hh
      nlinarith only [h,hh,mul_le_mul_of_nonneg_left hmax hη.le]
    have mBd : m*(a^2+b^2) ≤ a^2+u*b^2 := by
      nlinarith only [mul_le_mul_of_nonneg_right (min_le_left 1 u) (sq_nonneg a),
        mul_le_mul_of_nonneg_right (min_le_right 1 u) (sq_nonneg b)]
    have vBd : V p y ≤ C*(a^2+b^2) := by
      have tr := norm_add_le p (s • y)
      rw [norm_smul,Real.norm_eq_abs,abs_of_pos hs] at tr
      have negBd : -(a+s*b) ≤ ‖p+s • y‖ := by
        dsimp [a,b]
        linarith [norm_nonneg (p+s • y),norm_nonneg p,mul_nonneg hs.le (norm_nonneg y)]
      have tr₂ := sq_le_sq' negBd tr
      change a^2/2+‖p+s • y‖^2/2+u*b^2 ≤ _
      dsimp only [C]
      nlinarith only [tr₂,sq_nonneg (a-s*b),sq_nonneg b,sq_nonneg (s*a),
        sq_nonneg a,mul_nonneg hu.le (sq_nonneg a)]
    have eEq : (2+s)*η=g*m/2 := by dsimp [η]; field_simp
    have rEq : rate*C=g*m/2 := by dsimp [rate]; field_simp
    have totalErr := mul_le_mul_of_nonneg_left (err y (le_max_right a b)) hs.le
    have ep := err p (le_max_left a b)
    have vv := mul_le_mul_of_nonneg_left vBd hr.le
    rw [← mul_assoc,rEq] at vv
    dsimp only [V']
    change -s*(a^2+u*b^2)+_+_+_ ≤ _
    nlinarith only [sharp,ep,totalErr,congrArg (fun h => h*(a^2+b^2)) eEq,vv,
      mul_le_mul_of_nonneg_left mBd hg.le,congrArg (fun h => h*(a^2+u*b^2)) (show g=s-κ/w from rfl)]
  refine ⟨δ/2,half_pos hδ,rate,hr,fun p y adm dp dy init t ht => ?_⟩
  have der x (hx : 0 ≤ x) : HasDerivAt (fun t => V (p t) (y t)) (V' (p x) (y x)) x := by
    have hp := dp x hx
    have hy := dy x hx
    have q := hp.add (hy.const_smul s)
    have d := ((hp.norm_sq.div_const 2).add (q.norm_sq.div_const 2)).add (hy.norm_sq.const_mul u)
    convert d using 1
    dsimp only [V']
    simp only [Pi.add_apply,Pi.smul_apply,inner_add_right,inner_sub_right,inner_add_left,real_inner_smul_left,
      real_inner_smul_right,real_inner_self_eq_norm_sq,skew]
    rw [real_inner_comm (y x) (p x)]
    dsimp only [s]
    ring
  have trap x (hx : 0 ≤ x) : V (p x) (y x) ≤ δ/2 := by
    apply image_le_of_deriv_right_lt_deriv_boundary (f := fun t => V (p t) (y t))
      (f' := fun t => V' (p t) (y t)) (B := fun _ => δ/2) (B' := fun _ => 0)
      (a := 0) (b := x) (fun t ht => (der t ht.1).continuousAt.continuousWithinAt)
      (fun t ht => (der t ht.1).hasDerivWithinAt) init.le (fun t => hasDerivAt_const t _) _ ⟨hx,le_rfl⟩
    intro z hz he
    have b := diss (p z) (y z) (adm z hz.1) he.le
    change V (p z) (y z)=δ/2 at he
    rw [he] at b
    exact b.trans_lt (mul_neg_of_neg_of_pos (neg_lt_zero.mpr hr) (half_pos hδ))
  let F := fun t => Real.exp (rate*t)*V (p t) (y t)
  have fd x hx := (((hasDerivAt_id x).const_mul rate).exp).mul (der x hx)
  have mon : AntitoneOn F (Ici 0) := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
    (fun x hx => (fd x hx).continuousAt.continuousWithinAt)
    (fun x hx => (fd x (interior_subset hx)).hasDerivWithinAt)
    (fun x hx => by
      have h := diss (p x) (y x) (adm x (interior_subset hx)) (trap x (interior_subset hx))
      dsimp; nlinarith only [mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos (rate*x)).le
        (show rate*V (p x) (y x)+V' (p x) (y x) ≤ 0 by linarith)])
  have fin := mon self_mem_Ici ht ht
  change Real.exp (rate*t)*V (p t) (y t) ≤ Real.exp (rate*0)*V (p 0) (y 0) at fin
  rw [mul_zero,Real.exp_zero,one_mul] at fin
  rw [neg_mul,Real.exp_neg,inv_mul_eq_div]
  exact (le_div_iff₀ (Real.exp_pos _)).mpr (by simpa [mul_comm] using fin)

/-- The oscillator energy is equivalent to the squared joint reward/logit
norm. The constants depend only on the rate and temperature. -/
theorem balanced_energy_equivalent {u τ : ℝ} (hu : 0 < u) (hτ : 0 < τ) :
    ∃ m > 0, ∃ M > 0, ∀ v y : E,
      let V := balancedEnergy u (τ⁻¹ • v-y) y
      m*‖(v,y)‖^2 ≤ V ∧ V ≤ M*‖(v,y)‖^2 := by
  let X := ContinuousLinearMap.fst ℝ E E
  let Y := ContinuousLinearMap.snd ℝ E E
  let P := τ⁻¹ • X-Y
  let Q := P+(u+1) • Y
  let M := ‖P‖^2/2+‖Q‖^2/2+u
  let d := min (1/2:ℝ) u
  let k := 2*τ+1
  have hd : 0 < d := lt_min (by norm_num) hu
  have hk : 0 < k := by dsimp [k]; positivity
  refine ⟨d/k^2,by positivity,M,by dsimp [M]; positivity,fun v y => ?_⟩
  intro V
  let p := τ⁻¹ • v-y
  let z := (v,y)
  let w := (p,y)
  have db : d*‖w‖^2 ≤ V := by
    change d*(max ‖p‖ ‖y‖)^2 ≤ ‖p‖^2/2+‖p+(u+1) • y‖^2/2+u*‖y‖^2
    rcases le_total ‖p‖ ‖y‖ with h|h
    · rw [max_eq_right h]
      nlinarith only [mul_le_mul_of_nonneg_right (min_le_right (1/2:ℝ) u) (sq_nonneg ‖y‖),
        sq_nonneg ‖p‖,sq_nonneg ‖p+(u+1) • y‖,show d=min (1/2:ℝ) u from rfl]
    · rw [max_eq_left h]
      have hl : d ≤ 1/2 := min_le_left ..
      nlinarith only [mul_le_mul_of_nonneg_right hl (sq_nonneg ‖p‖),
        mul_nonneg hu.le (sq_nonneg ‖y‖),sq_nonneg ‖p+(u+1) • y‖]
  have sz : ‖z‖ ≤ k*‖w‖ := by
    have vv : τ • (p+y)=v := by simp [p,smul_smul,hτ.ne']
    have szv : ‖v‖ ≤ τ*(‖p‖+‖y‖) := by
      calc ‖v‖ = τ*‖p+y‖ := by conv_lhs => rw [← vv,norm_smul,Real.norm_eq_abs,abs_of_pos hτ]
           _ ≤ _ := mul_le_mul_of_nonneg_left (norm_add_le p y) hτ.le
    dsimp only [k]
    apply max_le
    · nlinarith only [szv,mul_le_mul_of_nonneg_left (norm_fst_le w) hτ.le,
        mul_le_mul_of_nonneg_left (norm_snd_le w) hτ.le,norm_nonneg w]
    · nlinarith only [norm_snd_le w,mul_nonneg hτ.le (norm_nonneg w)]
  constructor
  · have a := pow_le_pow_left₀ (norm_nonneg _) sz 2
    rw [mul_pow] at a
    have b := mul_le_mul_of_nonneg_left a (div_nonneg hd.le (sq_nonneg k))
    have eqn : (d/k^2)*k^2=d := div_mul_cancel₀ _ (pow_ne_zero _ hk.ne')
    rw [← mul_assoc,eqn] at b
    exact b.trans db
  · have bP := pow_le_pow_left₀ (norm_nonneg _) (P.le_opNorm z) 2
    have bQ := pow_le_pow_left₀ (norm_nonneg _) (Q.le_opNorm z) 2
    have bY := pow_le_pow_left₀ (norm_nonneg _) (norm_snd_le z) 2
    change ‖P z‖^2/2+‖Q z‖^2/2+u*‖z.2‖^2 ≤ M*‖z‖^2
    dsimp only [M]
    nlinarith only [bP,bQ,mul_le_mul_of_nonneg_left bY hu.le]

end Oscillator


section Application
variable {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]

noncomputable def balancedPool (ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) (x : ι → ℝ) : Pool ι :=
  mix (softmax x) uniformPool ε h₀ h₁

omit [DecidableEq ι] in
private theorem balancedPool_smooth {ε : ℝ} (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    ContDiff ℝ 1 (fun x : ι → ℝ => (balancedPool ε h₀ h₁ x).mass) := by
  apply contDiff_pi.mpr
  intro i
  unfold balancedPool mix softmax
  fun_prop (disch := intros; positivity)

private noncomputable def acceleration (P : ι → ι → ℝ) (α τ ε : ℝ)
    (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) (z : Scores ι × Scores ι) : Scores ι :=
  τ⁻¹ • euclideanScores ((-α) • rewardGradient P
    (balancedPool ε h₀ h₁ (euclideanScores.symm z.2))
    (τ • (euclideanScores.symm z.1+euclideanScores.symm z.2))) - z.1

omit [DecidableEq ι] in
private theorem acceleration_smooth (P : ι → ι → ℝ) (α τ ε : ℝ)
    (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) : ContDiff ℝ 1 (acceleration P α τ ε h₀ h₁) := by
  unfold acceleration
  apply ContDiff.sub _ contDiff_fst
  apply ContDiff.const_smul
  let G := fun z : Scores ι × Scores ι => (-α) • rewardGradient P (balancedPool ε h₀ h₁ (euclideanScores.symm z.2)) (τ • (euclideanScores.symm z.1+euclideanScores.symm z.2))
  change ContDiff ℝ 1 (euclideanScores ∘ G)
  refine (euclideanScores (ι := ι)).contDiff.comp (f := G) ?_
  dsimp only [G]
  apply ContDiff.const_smul
  apply contDiff_pi.mpr
  intro i
  dsimp [balancedPool,mix,softmax,rewardGradient,link]
  fun_prop (disch := intros; positivity)

private theorem acceleration_linearization (P : ι → ι → ℝ)
    (bal : ∀ i, ∑ j, (P i j-1/2)=0) {α τ ε : ℝ} (hτ : 0 < τ)
    (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) (z : Scores ι × Scores ι)
    (hc : z.1 ∈ centeredScores ι ∧ z.2 ∈ centeredScores ι) :
    let n : ℝ := Fintype.card ι
    let u := 4*α/n
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    let F := acceleration P α τ ε h₀ h₁
    fderiv ℝ F 0 z = -(u+1) • z.1-u • z.2+(u*(1-ε)/(n*τ)) • (A.toLpLin 2 2 z.2) := by
  intro n u A F
  let v := τ • (euclideanScores.symm z.1+euclideanScores.symm z.2)
  let y := euclideanScores.symm z.2
  have hv : ∑ j, v j=0 := by
    change (∑ j,τ*(z.1 j+z.2 j))=0
    rw [← mul_sum,sum_add_distrib,hc.1,hc.2,add_zero,mul_zero]
  have D i := (balanced_rlhf_derivative P bal α τ ε h₀ h₁ v y hv hc.2 i).1
  let G := fun t : ℝ => (-α) • rewardGradient P (balancedPool ε h₀ h₁ (t • y)) (t • v)
  let L := fun i => -u*v i+u*(1-ε)/n*action A y i
  have hG : HasDerivAt G L 0 := hasDerivAt_pi.mpr D
  have H := (euclideanScores.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt 0 hG).const_smul τ⁻¹
  have hline (c : Scores ι × Scores ι) : HasDerivAt (fun t : ℝ => t • c) c 0 := by
    simpa using (hasDerivAt_id (0:ℝ)).smul_const c
  have hcomp := (((acceleration_smooth P α τ ε h₀ h₁).differentiable (by norm_num) 0).hasFDerivAt)
  have hline0 : (fun t : ℝ => t • z) 0=0 := zero_smul _ _
  rw [← hline0] at hcomp
  have hd := hcomp.comp_hasDerivAt 0 (hline z)
  rw [hline0] at hd
  have path : (fun t : ℝ => F (t • z)) =
      (fun t : ℝ => τ⁻¹ • euclideanScores (G t) - t • z.1) := by
    funext t
    simp [F,acceleration,G,balancedPool,y,v,smul_add,smul_comm t τ]
  have hp := H.sub (hline z).fst
  have hd' : HasDerivAt (fun t : ℝ => F (t • z)) (fderiv ℝ F 0 z) 0 := hd
  rw [path] at hd'
  rw [hd'.unique hp]
  ext i
  change τ⁻¹*(-u*(τ*(z.1 i+z.2 i))+u*(1-ε)/n*action A y i)-z.1 i =
    -(u+1)*z.1 i-u*z.2 i+u*(1-ε)/(n*τ)*action A y i
  field_simp
  ring

omit [DecidableEq ι] in
private theorem uniform_target {v : ι → ℝ} (hv : ∑ i,v i=0) (τ : ℝ) :
    targetLogits uniformPool τ v = τ⁻¹ • v := by
  ext i
  have hn : (Fintype.card ι:ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp [targetLogits,center,uniform_mass,sum_add_distrib,← mul_sum,hv,nsmul_eq_mul,
    div_eq_inv_mul]

omit [DecidableEq ι] in
private theorem balanced_acceleration_zero (P : ι → ι → ℝ)
    (bal : ∀ i, ∑ j, (P i j-1/2)=0) (α τ ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    acceleration P α τ ε h₀ h₁ 0=0 := by
  have hp : balancedPool ε h₀ h₁ (0 : ι → ℝ) = uniformPool := by
    apply Pool.ext
    ext i
    simp [balancedPool,mix,uniformPool]; ring
  have g0 : rewardGradient P (uniformPool : Pool ι) 0=0 := by
    ext i
    have row : (∑ j,(1/2-P i j))=0 := by
      simp_rw [show ∀ j,1/2-P i j= -(P i j-1/2) from fun j => by ring,sum_neg_distrib,bal,neg_zero]
    simp [rewardGradient,uniform_mass,link,← mul_sum]
    norm_num [sum_sub_distrib,nsmul_eq_mul] at row ⊢
    exact row
  simp [acceleration,hp,g0]

omit [DecidableEq ι] in
/-- Centering of both coordinates is preserved by the full nonlinear flow. -/
private theorem centered_flow (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    (τ α : ℝ) (sample : (ι → ℝ) → Pool ι) (w : ℝ → RewardState ι)
    (dw : ∀ t, HasDerivAt w (rlhfField P ρ τ α sample (w t)) t)
    (cr : ∑ i,(w 0).1 i=0) (cx : ∑ i,(w 0).2 i=0) (u : ℝ) :
    (∑ i,(w u).1 i)=0 ∧ (∑ i,(w u).2 i)=0 := by
  constructor
  · have der a : HasDerivAt (fun v => ∑ i,(w v).1 i) 0 a := by
      convert HasDerivAt.fun_sum (u := univ) (fun i _ => hasDerivAt_pi.mp (dw a).fst i) using 1
      change 0=∑ i,-α*rewardGradient P _ _ i
      rw [← mul_sum,reward_gradient_sum _ hP,mul_zero]
    have eqn := is_const_of_deriv_eq_zero (fun t => (der t).differentiableAt) (fun t => (der t).deriv) u 0
    simpa [cr] using eqn
  · have der a : HasDerivAt (fun v => ∑ i,(w v).2 i) (-(∑ i,(w a).2 i)) a := by
      convert HasDerivAt.fun_sum (u := univ) (fun i _ => hasDerivAt_pi.mp (dw a).snd i) using 1
      change _ = ∑ i,(targetLogits ρ τ (w a).1 i-(w a).2 i)
      rw [sum_sub_distrib,show (∑ i,targetLogits ρ τ (w a).1 i)=0 from centered_sum _,zero_sub]
    have zero a : HasDerivAt (fun v => Real.exp v*(∑ i,(w v).2 i)) 0 a := by
      convert (Real.hasDerivAt_exp a).mul (der a) using 1; ring
    have eqn := is_const_of_deriv_eq_zero (fun t => (zero t).differentiableAt) (fun t => (zero t).deriv) u 0
    simpa [cx,(Real.exp_ne_zero _)] using eqn


private theorem balanced_trajectory (P : ι → ι → ℝ) (hP : Admissible P)
    (bal : ∀ i, ∑ j,(P i j-1/2)=0) {α τ ε : ℝ} (hτ : 0 < τ)
    (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) (w : ℝ → RewardState ι)
    (dw : ∀ t,HasDerivAt w (rlhfField P uniformPool τ α (balancedPool ε h₀ h₁) (w t)) t)
    (cr : (∑ i,(w 0).1 i)=0) (cx : (∑ i,(w 0).2 i)=0) :
    let n : ℝ := Fintype.card ι
    let u := 4*α/n
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    let B := fun y : Scores ι => (u*(1-ε)/(n*τ)) • (A.toLpLin 2 2 y)
    let F := acceleration P α τ ε h₀ h₁
    let e := fun z : Scores ι × Scores ι => F z - fderiv ℝ F 0 z
    let D : Set (Scores ι × Scores ι) := {z | z.1 ∈ centeredScores ι ∧ z.2 ∈ centeredScores ι}
    let y := fun t => euclideanScores (w t).2
    let v := fun t => euclideanScores (w t).1
    let p := fun t => τ⁻¹ • v t - y t
    (∀ t ≥ 0, (p t,y t) ∈ D) ∧ (∀ t, HasDerivAt y (p t) t) ∧
    ∀ t ≥ 0, HasDerivAt p (-(u+1) • p t-u • y t+B (y t)+e (p t,y t)) t := by
  intro n u A B F e D y v p
  have centerAt t := centered_flow P hP uniformPool τ α (balancedPool ε h₀ h₁) w dw
    cr cx t
  have adm t (_ : 0 ≤ t) : (p t,y t) ∈ D := by
    have hr : v t ∈ centeredScores ι := (centerAt t).1
    have hy : y t ∈ centeredScores ι := (centerAt t).2
    exact ⟨(centeredScores ι).sub_mem ((centeredScores ι).smul_mem _ hr) hy,hy⟩
  have dy t : HasDerivAt y (p t) t := by
    have d := euclideanScores.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt t (dw t).snd
    apply d.congr_deriv
    change euclideanScores (targetLogits uniformPool τ (w t).1-(w t).2)=_
    rw [uniform_target (centerAt t).1,map_sub,map_smul]
  have dp t (ht : 0 ≤ t) :
      HasDerivAt p (-(u+1) • p t-u • y t+B (y t)+e (p t,y t)) t := by
    have dv := euclideanScores.toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt t (dw t).fst
    have d := (dv.const_smul τ⁻¹).sub (dy t)
    apply d.congr_deriv
    have lin := acceleration_linearization P bal (α := α) hτ h₀ h₁ (p t,y t) (adm t ht)
    change _ = _ + (F (p t,y t)-fderiv ℝ F 0 (p t,y t))
    rw [lin]
    change _ = _ + (F (p t,y t)-(-(u+1) • p t-u • y t+B (y t)))
    rw [add_sub_cancel]
    have vEq : τ • (euclideanScores.symm (p t)+euclideanScores.symm (y t))=(w t).1 := by
      simp [p,v,y,smul_smul,hτ.ne']
    dsimp only [F,acceleration]
    rw [vEq]
    rfl
  exact ⟨adm,dy,dp⟩

omit [Nonempty ι] in
private theorem feedback_skew (P : ι → ι → ℝ) (hP : Admissible P) (c : ℝ)
    (y : Scores ι) :
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    inner ℝ y (c • (A.toLpLin 2 2 y))=0 := by
  intro A
  let L := (A.toLpLin 2 2).toContinuousLinearMap
  rw [real_inner_smul_right]
  have hs i j : A j i = -A i j := by dsimp [A]; linarith [hP.reciprocal i j]
  have h := skew_quadratic A hs (fun i => y i)
  have eq : inner ℝ y (L y) = ∑ i,y i*action A (fun j => y j) i := by
    change (∑ i,(L y) i*y i)=_
    apply sum_congr rfl
    intro i _
    exact mul_comm _ _
  change c*inner ℝ y (L y)=0
  rw [eq,h,mul_zero]

omit [DecidableEq ι] in
private theorem acceleration_remainder (P : ι → ι → ℝ)
    (bal : ∀ i, ∑ j,(P i j-1/2)=0) (α τ ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1)
    (D : Set (Scores ι × Scores ι)) :
    let F := acceleration P α τ ε h₀ h₁
    let e := fun z : Scores ι × Scores ι => F z - fderiv ℝ F 0 z
    ∀ η > 0, ∃ R > 0, ∀ z ∈ D, ‖z‖ < R → ‖e z‖ ≤ η*‖z‖ := by
  intro F e
  have zero : F 0=0 := balanced_acceleration_zero P bal α τ ε h₀ h₁
  have rem (η : ℝ) (hη : 0 < η) : ∃ R > 0, ∀ z ∈ D, ‖z‖ < R → ‖e z‖ ≤ η*‖z‖ := by
    have hd := ((acceleration_smooth P α τ ε h₀ h₁).differentiable (by norm_num) 0).hasFDerivAt
    obtain ⟨R,hR,hr⟩ := Metric.eventually_nhds_iff.mp (hd.isLittleO.bound hη)
    refine ⟨R,hR,fun z _ hz => ?_⟩
    have hh := hr (y := z) (by simpa using hz)
    change ‖F z-F 0-fderiv ℝ F 0 (z-0)‖ ≤ η*‖z-0‖ at hh
    simpa [e,zero] using hh
  exact rem

set_option maxHeartbeats 800000 in
/-- Strictly below the T4(c) threshold the uniform mixed-sampling RLHF
equilibrium is locally exponentially stable. The energy is positive definite
in the centered logit and reward coordinates (p = reward / τ − logits). -/
theorem balanced_rlhf_stable (P : ι → ι → ℝ) (hP : Admissible P)
    (bal : ∀ i, ∑ j,(P i j-1/2)=0) {α τ ε : ℝ}
    (hα : 0 < α) (hτ : 0 < τ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    let n : ℝ := Fintype.card ι
    let u := 4*α/n
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    let Ω := ‖(A.toLpLin 2 2).toContinuousLinearMap‖/(n*τ)
    (1-ε)^2*Ω^2 < u+2+1/u →
    let V := fun w : RewardState ι => balancedEnergy u
      (τ⁻¹ • euclideanScores w.1-euclideanScores w.2) (euclideanScores w.2)
    let f := rlhfField P uniformPool τ α (balancedPool ε h₀ h₁)
    ∃ δ > 0, ∃ rate > 0, ∀ w₀ : RewardState ι,
      (∑ i,w₀.1 i)=0 → (∑ i,w₀.2 i)=0 → V w₀ < δ →
      (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (f (w t)) t) ∧
      ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (f (w t)) t) →
        ∀ t ≥ 0,V (w t) ≤ Real.exp (-rate*t)*V w₀ := by
  intro n u A Ω gap V f
  let L := (A.toLpLin 2 2).toContinuousLinearMap
  let c := u*(1-ε)/(n*τ)
  let B : Scores ι → Scores ι := fun y => c • L y
  let κ := c*‖L‖
  have hn : 0 < n := by dsimp [n]; positivity
  have hu : 0 < u := by dsimp [u]; positivity
  have hc : 0 ≤ c := div_nonneg (mul_nonneg hu.le (sub_nonneg.mpr h₁)) (mul_pos hn hτ).le
  have hk : 0 ≤ κ := mul_nonneg hc (norm_nonneg _)
  have skew (y : Scores ι) : inner ℝ y (B y)=0 := feedback_skew P hP c y
  have bound (y : Scores ι) : ‖B y‖ ≤ κ*‖y‖ := by
    dsimp only [B,κ]; rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg hc,mul_assoc]
    exact mul_le_mul_of_nonneg_left (L.le_opNorm y) hc
  have gain : κ^2 < u*(u+1)^2 := by
    have ek : κ=u*((1-ε)*Ω) := by dsimp [κ,c,Ω,L]; ring
    have h := mul_lt_mul_of_pos_left gap (sq_pos_of_pos hu)
    rw [ek,mul_pow,mul_pow]
    convert h using 1
    field_simp
    ring
  let F := acceleration P α τ ε h₀ h₁
  let e := fun z : Scores ι × Scores ι => F z - fderiv ℝ F 0 z
  let D : Set (Scores ι × Scores ι) := {z | z.1 ∈ centeredScores ι ∧ z.2 ∈ centeredScores ι}
  have rem := acceleration_remainder P bal α τ ε h₀ h₁ D
  obtain ⟨δ,hδ,rate,hr,dec⟩ := balanced_oscillator_decay hu hk gain B skew bound D e rem
  refine ⟨δ,hδ,rate,hr,fun w₀ cr cx init => ⟨rlhf_global_flow P hP uniformPool τ α _
    (balancedPool_smooth h₀ h₁) w₀,?_⟩⟩
  intro w start dw
  let y := fun t => euclideanScores (w t).2
  let v := fun t => euclideanScores (w t).1
  let p := fun t => τ⁻¹ • v t - y t
  obtain ⟨adm,dy,dp⟩ := balanced_trajectory P hP bal hτ h₀ h₁ w dw
    (by rwa [start]) (by rwa [start])
  intro t ht
  have in0 : balancedEnergy u (p 0) (y 0)<δ := by change V (w 0)<δ; rwa [start]
  have out := dec p y adm dp (fun s _ => dy s) in0 t ht
  change V (w t) ≤ Real.exp (-rate*t)*V (w 0) at out
  rwa [start] at out

/-- Forward solutions in the stable region decay exponentially in the joint
Euclidean reward/logit norm. -/
theorem balanced_rlhf_exponential (P : ι → ι → ℝ) (hP : Admissible P)
    (bal : ∀ i, ∑ j,(P i j-1/2)=0) {α τ ε : ℝ}
    (hα : 0 < α) (hτ : 0 < τ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    let n : ℝ := Fintype.card ι
    let u := 4*α/n
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    let Ω := ‖(A.toLpLin 2 2).toContinuousLinearMap‖/(n*τ)
    (1-ε)^2*Ω^2 < u+2+1/u →
    let size := fun w : RewardState ι => ‖(euclideanScores w.1,euclideanScores w.2)‖
    let f := rlhfField P uniformPool τ α (balancedPool ε h₀ h₁)
    ∃ δ > 0, ∃ C > 0, ∃ rate > 0, ∀ w₀ : RewardState ι,
      (∑ i,w₀.1 i)=0 → (∑ i,w₀.2 i)=0 → size w₀ < δ →
      (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (f (w t)) t) ∧
      ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (f (w t)) t) →
        ∀ t ≥ 0,size (w t) ≤ C*Real.exp (-rate*t)*size w₀ := by
  intro n u A Ω gap size f
  have hu : 0 < u := by dsimp [u,n]; positivity
  let V := fun w : RewardState ι => balancedEnergy u
    (τ⁻¹ • euclideanScores w.1-euclideanScores w.2) (euclideanScores w.2)
  obtain ⟨m,hm,M,hM,bd⟩ := balanced_energy_equivalent (E := Scores ι) hu hτ
  have bounds (w : RewardState ι) : m*size w^2 ≤ V w ∧ V w ≤ M*size w^2 :=
    bd (euclideanScores w.1) (euclideanScores w.2)
  obtain ⟨d,hd,r,hr,stab⟩ := balanced_rlhf_stable P hP bal hα hτ h₀ h₁ gap
  let δ := Real.sqrt (d/M)
  let C := Real.sqrt (M/m)
  have dpos : 0 < δ := Real.sqrt_pos.2 (div_pos hd hM)
  have cpos : 0 < C := Real.sqrt_pos.2 (div_pos hM hm)
  refine ⟨δ,dpos,C,cpos,r/2,half_pos hr,fun w₀ cr cx init => ?_⟩
  have ib : V w₀ < d := by
    apply (bounds w₀).2.trans_lt
    have sq := mul_self_lt_mul_self (show 0 ≤ size w₀ from norm_nonneg _) init
    have deq : δ^2=d/M := Real.sq_sqrt (div_pos hd hM).le
    apply (lt_div_iff₀' hM).mp
    nlinarith
  obtain ⟨existsSol,allSol⟩ := stab w₀ cr cx ib
  refine ⟨existsSol,fun w start dw t ht => ?_⟩
  have dec : V (w t) ≤ Real.exp (-r*t)*V w₀ := allSol w start dw t ht
  have h := (bounds (w t)).1.trans (dec.trans (mul_le_mul_of_nonneg_left (bounds w₀).2 (Real.exp_pos _).le))
  have ceq : C^2=M/m := Real.sq_sqrt (div_pos hM hm).le
  have ex : Real.exp (-(r/2)*t)^2=Real.exp (-r*t) := by rw [sq,← Real.exp_add]; congr 1; ring
  have bound : (C*Real.exp (-(r/2)*t)*size w₀)^2=(M/m)*Real.exp (-r*t)*size w₀^2 := by
    rw [mul_pow,mul_pow,ceq,ex]
  have scalar : m*(M/m)=M := by field_simp
  have hh : size (w t)^2 ≤ (C*Real.exp (-(r/2)*t)*size w₀)^2 := by
    apply le_of_mul_le_mul_left _ hm
    rw [bound]
    nlinarith only [h,congrArg (fun x => x*Real.exp (-r*t)*size w₀^2) scalar]
  have positive : 0 ≤ C*Real.exp (-(r/2)*t)*size w₀ :=
    mul_nonneg (mul_pos cpos (Real.exp_pos _)).le (norm_nonneg _)
  nlinarith only [positive,hh,show 0 ≤ size (w t) from norm_nonneg _]

/-- Above the T4(c) threshold arbitrarily small centered perturbations of the
uniform equilibrium leave a fixed open ball in joint reward/logit space. -/
theorem balanced_rlhf_unstable (P : ι → ι → ℝ) (hP : Admissible P)
    (bal : ∀ i, ∑ j,(P i j-1/2)=0) {α τ ε : ℝ}
    (hα : 0 < α) (hτ : 0 < τ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    let n : ℝ := Fintype.card ι
    let u := 4*α/n
    let A : Matrix ι ι ℝ := fun i j => P i j-1/2
    let Ω := ‖(A.toLpLin 2 2).toContinuousLinearMap‖/(n*τ)
    u+2+1/u < (1-ε)^2*Ω^2 →
    let size := fun w : RewardState ι => ‖(euclideanScores w.1,euclideanScores w.2)‖
    let f := rlhfField P uniformPool τ α (balancedPool ε h₀ h₁)
    ∃ R > 0, ∀ δ > 0, ∃ w₀ : RewardState ι,
      (∑ i,w₀.1 i)=0 ∧ (∑ i,w₀.2 i)=0 ∧ size w₀ < δ ∧
      (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (f (w t)) t) ∧
      ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (f (w t)) t) →
        ∃ t ≥ 0,R ≤ size (w t) := by
  intro n u A Ω gap size f
  let L := (A.toLpLin 2 2).toContinuousLinearMap
  let c := u*(1-ε)/(n*τ)
  let B := c • L
  have hn : 0 < n := by dsimp [n]; positivity
  have hu : 0 < u := by dsimp [u]; positivity
  have hc : 0 ≤ c := div_nonneg (mul_nonneg hu.le (sub_nonneg.mpr h₁)) (mul_pos hn hτ).le
  have skew (x y : Scores ι) : inner ℝ (B x) y= -inner ℝ x (B y) := by
    have sk z : inner ℝ z (B z)=0 := feedback_skew P hP c z
    have h := sk (x+y)
    rw [map_add,inner_add_left,inner_add_right,inner_add_right,sk,sk,← real_inner_comm y (B x)] at h
    linarith
  have growth : u*(u+1)^2 < ‖B‖^2 := by
    have eq : ‖B‖=u*((1-ε)*Ω) := by
      dsimp only [B]; rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg hc]
      dsimp [c,Ω,L]; ring
    rw [eq,mul_pow,mul_pow]
    have hh := mul_lt_mul_of_pos_left gap (sq_pos_of_pos hu)
    convert hh using 1
    field_simp
    ring
  let J := fun z : Scores ι × Scores ι => (-(u+1) • z.1-u • z.2+B z.2,z.1)
  obtain ⟨C,q,g,μ,qim,qpos,hg,hm,core⟩ := oscillator_growing_form u hu B skew growth
  have centered_q : q ∈ centeredScores ι := by
    obtain ⟨x,rfl⟩ := qim
    change (∑ i,c*action A (fun j => x j) i)=0
    rw [← mul_sum]
    have col j : ∑ i,A i j=0 := by
      have sk i : A i j= -A j i := by dsimp [A]; linarith [hP.reciprocal i j]
      simp only [sk,sum_neg_distrib,show (∑ i,A j i)=0 from bal j,neg_zero]
    simp [action,sum_comm (f := fun i j => A i j*x j),← sum_mul,col]
  let F := acceleration P α τ ε h₀ h₁
  let e := fun z : Scores ι × Scores ι => F z-fderiv ℝ F 0 z
  let D : Set (Scores ι × Scores ι) := {z | z.1 ∈ centeredScores ι ∧ z.2 ∈ centeredScores ι}
  let E := fun z : Scores ι × Scores ι => (e z, (0 : Scores ι))
  have rem η (hη : 0 < η) : ∃ R > 0, ∀ z ∈ D, ‖z‖ < R → ‖E z‖ ≤ η*‖z‖ := by
    obtain ⟨R,hR,h⟩ := acceleration_remainder P bal α τ ε h₀ h₁ D η hη
    exact ⟨R,hR,fun z hz zr => by simpa [E,Prod.norm_def] using h z hz zr⟩
  obtain ⟨R,hR,escape⟩ := chetaev_escape C J E D hg hm core rem
  let U : (Scores ι × Scores ι) →L[ℝ] Scores ι × Scores ι :=
    (τ⁻¹ • ContinuousLinearMap.fst ℝ (Scores ι) (Scores ι)-ContinuousLinearMap.snd ℝ (Scores ι) (Scores ι)).prod (ContinuousLinearMap.snd ℝ (Scores ι) (Scores ι))
  have up : 0 < ‖U‖+1 := by positivity
  refine ⟨R/(‖U‖+1),div_pos hR up,fun δ hδ => ?_⟩
  let amp := δ/(τ*‖q‖+1)
  have lp : 0 < amp := div_pos hδ (by positivity)
  let w₀ : RewardState ι := (euclideanScores.symm (τ • (amp • q)),0)
  have cr : (∑ i,w₀.1 i)=0 := (centeredScores ι).smul_mem τ ((centeredScores ι).smul_mem amp centered_q)
  have cx : (∑ i,w₀.2 i)=0 := by simp [w₀]
  have init : size w₀ < δ := by
    change max ‖euclideanScores w₀.1‖ ‖euclideanScores w₀.2‖ < δ
    apply max_lt _ (by simpa [w₀] using hδ)
    simp only [w₀,ContinuousLinearEquiv.apply_symm_apply,norm_smul,Real.norm_eq_abs,abs_of_pos hτ,abs_of_pos lp]
    have eq : amp*(τ*‖q‖+1)=δ := div_mul_cancel₀ _ (by positivity)
    nlinarith only [eq,lp]
  refine ⟨w₀,cr,cx,init,rlhf_global_flow P hP uniformPool τ α _ (balancedPool_smooth h₀ h₁) w₀,?_⟩
  intro w start dw
  let y := fun t => euclideanScores (w t).2
  let p := fun t => τ⁻¹ • euclideanScores (w t).1 - y t
  let z := fun t => (p t,y t)
  obtain ⟨adm,dy,dp⟩ := balanced_trajectory P hP bal hτ h₀ h₁ w dw (by rwa [start]) (by rwa [start])
  have initZ : z 0=amp • (q,0) := by simp [z,p,y,start,w₀,smul_smul,hτ.ne',Prod.smul_mk]
  have positive : 0 < C (z 0) (z 0) := by
    rw [initZ]; simp only [map_smul,ContinuousLinearMap.smul_apply,smul_eq_mul]
    positivity
  have dz t (ht : 0 ≤ t) : HasDerivAt z (J (z t)+E (z t)) t := by
    convert (dp t ht).prodMk (dy t) using 1
    exact Prod.ext rfl (add_zero _)
  obtain ⟨t,ht,exit⟩ := escape z positive adm dz
  have eq : z t=U (euclideanScores (w t).1,euclideanScores (w t).2) := rfl
  rw [eq] at exit
  refine ⟨t,ht,(div_le_iff₀ up).mpr ?_⟩
  have bound := U.le_opNorm (euclideanScores (w t).1,euclideanScores (w t).2)
  change _ ≤ ‖U‖*size (w t) at bound
  nlinarith only [exit,bound,show 0 ≤ size (w t) from norm_nonneg _]

end Application

end PreferenceLearning
