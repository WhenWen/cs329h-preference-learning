import Mathlib

namespace PreferenceLearning
open Set Filter Metric
open scoped Topology

section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Chetaev's quadratic form for a damped oscillator with skew forcing,
after shifting the growth exponent. Here T = −B² − ab² I. -/
private noncomputable def oscillatorForm (a b : ℝ) (T B : E →L[ℝ] E) :
    (E × E) →L[ℝ] (E × E) →L[ℝ] ℝ :=
  let X := ContinuousLinearMap.fst ℝ E E
  let Y := ContinuousLinearMap.snd ℝ E E
  let W : E →L[ℝ] E →L[ℝ] ℝ := (innerSL ℝ).bilinearComp (ContinuousLinearMap.id ℝ E) T
  let H := -(B ∘L B)
  let D := b^2 • ContinuousLinearMap.id ℝ E + H
  let m := b*(1+a)
  let K := D + (1+a) • B
  let L := (a*m) • ContinuousLinearMap.id ℝ E + b • D
  m • W.bilinearComp X X + (2:ℝ) • W.bilinearComp X (K ∘L Y) + W.bilinearComp Y (L ∘L Y)

private theorem oscillatorForm_identity (a b : ℝ) (B : E →L[ℝ] E)
    (sk : ∀ x y,inner ℝ (B x) y= -inner ℝ x (B y)) (q y : E) :
    let H := -(B ∘L B)
    let T := H-(a*b^2) • ContinuousLinearMap.id ℝ E
    let C := oscillatorForm a b T B
    let z := (q,y)
    let v := (-b • q-a • y+B y,q)
    C v z+C z v=2*(‖T q‖^2+‖T y‖^2) := by
  intro H T C z v
  let W : E →L[ℝ] E →L[ℝ] ℝ := (innerSL ℝ).bilinearComp (ContinuousLinearMap.id ℝ E) T
  have Hsym x y : inner ℝ (H x) y = inner ℝ x (H y) := by
    change inner ℝ (-(B (B x))) y=inner ℝ x (-(B (B y)))
    rw [inner_neg_left,inner_neg_right,sk,sk,neg_neg]
  have Tsym x y : inner ℝ (T x) y = inner ℝ x (T y) := by
    change inner ℝ (H x-(a*b^2) • x) y=inner ℝ x (H y-(a*b^2) • y)
    rw [inner_sub_left,inner_sub_right,real_inner_smul_left,real_inner_smul_right,Hsym]
  have TB x : T (B x)=B (T x) := by
    change -(B (B (B x)))-(a*b^2) • B x=B (-(B (B x))-(a*b^2) • x)
    rw [map_sub,map_neg,map_smul]
  have swap x y : W x y = W y x := (real_inner_comm _ _).trans (Tsym y x)
  have wsk x y : W (B x) y = -W x (B y) := by
    change inner ℝ (B x) (T y) = -inner ℝ x (T (B y))
    rw [sk,TB]
  have ws x : W x (B x)=0 := by linarith only [swap (B x) x,wsk x x]
  have wh x y : W x (H y) = W (B x) (B y) := by
    change W x (-(B (B y)))=_
    rw [map_neg,wsk]
  have Tnorm x : ‖T x‖^2=W (B x) (B x)-(a*b^2)*W x x := by
    rw [← real_inner_self_eq_norm_sq]
    change inner ℝ (H x-(a*b^2) • x) (T x)=_
    rw [inner_sub_left,real_inner_smul_left]
    change W (H x) x-(a*b^2)*W x x=_
    rw [swap (H x) x,wh]
  let K := b^2 • ContinuousLinearMap.id ℝ E + H + (1+a) • B
  let L := (a*(b*(1+a))) • ContinuousLinearMap.id ℝ E +
    b • (b^2 • ContinuousLinearMap.id ℝ E + H)
  have cVal (x y : E × E) : C x y = b*(1+a)*W x.1 y.1 +
      2*W x.1 (K y.2) + W x.2 (L y.2) := rfl
  rw [cVal,cVal,Tnorm,Tnorm]
  simp only [v,z,K,L,ContinuousLinearMap.add_apply,ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.id_apply,map_add,map_smul,map_sub,ContinuousLinearMap.sub_apply,
    ContinuousLinearMap.add_apply,ContinuousLinearMap.smul_apply,smul_eq_mul]
  have odd : W y (B q) = -W q (B y) := (swap _ _).trans (wsk _ _)
  have even : W y (B (B q))=W q (B (B y)) := by rw [swap,wsk,wsk,neg_neg]
  have cube : W y (B (B (B y)))=0 := by linarith only [wsk y (B (B y)),ws (B y)]
  simp only [wh,wsk,ws,swap y q,odd,even,cube]
  ring
end


section Escape
variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

/-- A strict quadratic Chetaev inequality forces escape for every nonlinear
trajectory starting in its positive cone. -/
theorem chetaev_escape (C : Z →L[ℝ] Z →L[ℝ] ℝ) (J e : Z → Z) (D : Set Z)
    {γ μ : ℝ} (hg : 0 < γ) (hm : 0 < μ)
    (core : ∀ x, γ*C x x + μ*‖x‖^2 ≤ C (J x) x+C x (J x))
    (rem : ∀ η > 0, ∃ R > 0, ∀ x ∈ D, ‖x‖ < R → ‖e x‖ ≤ η*‖x‖) :
    ∃ R > 0, ∀ z : ℝ → Z, 0 < C (z 0) (z 0) →
      (∀ t ≥ 0, z t ∈ D) → (∀ t ≥ 0, HasDerivAt z (J (z t)+e (z t)) t) →
      ∃ t ≥ 0, R ≤ ‖z t‖ := by
  let η := μ/(2*‖C‖+1)
  have hp : 0 < 2*‖C‖+1 := by positivity
  have hη : 0 < η := div_pos hm hp
  obtain ⟨R,hR,small⟩ := rem η hη
  have bd (x y : Z) : |C x y| ≤ ‖C‖*‖x‖*‖y‖ :=
    ((C x).le_opNorm y).trans (mul_le_mul_of_nonneg_right (C.le_opNorm x) (norm_nonneg _))
  refine ⟨R,hR,fun z init adm dz => ?_⟩
  by_contra! trapped
  let V := fun t => C (z t) (z t)
  let dV := fun t => C (J (z t)+e (z t)) (z t)+C (z t) (J (z t)+e (z t))
  have dv t (ht : 0 ≤ t) : HasDerivAt V (dV t) t :=
    (C.hasFDerivAt.comp_hasDerivAt t (dz t ht)).clm_apply (dz t ht)
  have grow t (ht : 0 ≤ t) : γ*V t ≤ dV t := by
    let x := z t
    have err : ‖e x‖ ≤ η*‖x‖ := small _ (adm t ht) (trapped t ht)
    have e₁ := neg_le_of_abs_le ((bd (e x) x).trans (by gcongr : _ ≤ ‖C‖*(η*‖x‖)*‖x‖))
    have e₂ := neg_le_of_abs_le ((bd x (e x)).trans (by gcongr : _ ≤ ‖C‖*‖x‖*(η*‖x‖)))
    have eq : η*(2*‖C‖+1)=μ := div_mul_cancel₀ _ hp.ne'
    change γ*C x x ≤ C (J x+e x) x +C x (J x+e x)
    rw [map_add,ContinuousLinearMap.add_apply,map_add]
    nlinarith only [core x,e₁,e₂,congrArg (fun s => s*‖x‖^2) eq,mul_nonneg hη.le (sq_nonneg ‖x‖)]
  let f := fun t => Real.exp (-γ*t)*V t
  have fd t ht := (((hasDerivAt_id t).const_mul (-γ)).exp).mul (dv t ht)
  have mono : MonotoneOn f (Ici 0) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0)
    (fun x hx => (fd x hx).continuousAt.continuousWithinAt)
    (fun x hx => (fd x (interior_subset hx)).hasDerivWithinAt)
    (fun x hx => by
      have h := grow x (interior_subset hx)
      dsimp
      nlinarith only [mul_nonneg (Real.exp_pos (-γ*x)).le (sub_nonneg.mpr h)])
  have ub t (ht : 0 ≤ t) : V t ≤ ‖C‖*R^2 := by
    apply (le_abs_self _).trans ((bd (z t) (z t)).trans _)
    rw [pow_two,mul_assoc]; gcongr <;> exact (trapped t ht).le
  let t := (‖C‖*R^2/V 0+1)/γ
  have v0 : 0 < V 0 := init
  have nt : 0 ≤ t := by dsimp [t]; positivity
  have fbound := mono self_mem_Ici nt nt
  change Real.exp (-γ*0)*V 0 ≤ Real.exp (-γ*t)*V t at fbound
  rw [mul_zero,Real.exp_zero,one_mul,neg_mul,Real.exp_neg,inv_mul_eq_div] at fbound
  have lower := (le_div_iff₀ (Real.exp_pos _)).mp fbound
  have tt : γ*t = ‖C‖*R^2/V 0+1 := by dsimp [t]; field_simp
  have large := Real.add_one_le_exp (γ*t)
  have hl : ‖C‖*R^2/V 0 < Real.exp (γ*t) := by linarith
  exact ((div_lt_iff₀ v0).mp hl).not_ge ((by simpa [mul_comm] using lower : Real.exp (γ*t)*V 0 ≤ V t).trans (ub t nt))
end Escape

section Growing
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Exact nonlinear instability certificate for supercritical skew feedback.
The witness velocity belongs to the image of the feedback operator. -/
theorem oscillator_growing_form (u : ℝ) (hu : 0 < u) (B : E →L[ℝ] E)
    (sk : ∀ x y, inner ℝ (B x) y= -inner ℝ x (B y)) (grow : u*(u+1)^2 < ‖B‖^2) :
    let J := fun z : E × E => (-(u+1) • z.1-u • z.2+B z.2,z.1)
    ∃ (C : (E × E) →L[ℝ] (E × E) →L[ℝ] ℝ) (q : E) (γ μ : ℝ),
      q ∈ Set.range B ∧ 0 < C (q,0) (q,0) ∧ 0 < γ ∧ 0 < μ ∧
      ∀ z, γ*C z z+μ*‖z‖^2 ≤ C (J z) z + C z (J z) := by
  intro J
  let H := -(B ∘L B)
  obtain ⟨r,hr,avoid⟩ := (Ioo_infinite grow).exists_notMem_finite (Module.End.finite_spectrum H.toLinearMap)
  let s := u+1
  let poly := fun g : ℝ => (u+g*s+g^2)*(s+2*g)^2
  have hs : 1 < s := by dsimp [s]; linarith
  have hr₀ : 0 < r := (mul_pos hu (sq_pos_of_pos (by linarith : 0 < u+1))).trans hr.1
  let M := r+1
  have hM : 0 < M := by dsimp [M]; positivity
  have bound : r ≤ poly M := by
    have first : r ≤ u+M*s+M^2 := by nlinarith only [mul_le_mul_of_nonneg_left hs.le hM.le,hu,sq_nonneg M,show M=r+1 from rfl]
    have second : 1 ≤ (s+2*M)^2 := by nlinarith [sq_nonneg (s+2*M-1)]
    exact (le_mul_of_one_le_right (hr₀.le.trans first) second).trans' first
  obtain ⟨g,hgI,hgEq⟩ := intermediate_value_Icc hM.le (f := poly)
    (by dsimp [poly]; fun_prop) (show r ∈ Icc (poly 0) (poly M) from ⟨by simpa [poly,s] using hr.1.le,bound⟩)
  have hg : 0 < g := lt_of_le_of_ne hgI.1 (by
    rintro rfl; exact hr.1.ne (by simpa [poly,s] using hgEq))
  let a := u+g*s+g^2
  let b := s+2*g
  have ha : 0 < a := by dsimp [a]; positivity [hs.le.trans_lt' one_pos]
  have hb : 0 < b := by dsimp [b]; linarith
  have eqr : a*b^2=r := hgEq
  let T := H-(a*b^2) • ContinuousLinearMap.id ℝ E
  have inj : Function.Injective T := by
    apply (injective_iff_map_eq_zero T.toLinearMap).mpr
    intro v hv
    by_contra nv
    apply avoid
    apply Module.End.hasEigenvalue_iff_mem_spectrum.mp
    have he : H v-(a*b^2) • v=0 := hv
    rw [eqr] at he
    have eig : v ∈ Module.End.eigenspace H.toLinearMap r := Module.End.mem_eigenspace_iff.mpr (sub_eq_zero.mp he)
    exact fun eqn => nv ((Submodule.mem_bot ℝ).mp (eqn ▸ eig))
  obtain ⟨K,hK,antilip⟩ := T.toLinearMap.injective_iff_antilipschitz.mp inj
  have kp : 0 < (K:ℝ) := hK
  have kBd x : ‖x‖ ≤ (K:ℝ)*‖T x‖ := by simpa using antilip.le_mul_dist x 0
  have sqrtLt : Real.sqrt r < ‖B‖ := by nlinarith [Real.sq_sqrt hr₀.le,hr.2,Real.sqrt_nonneg r,norm_nonneg B]
  obtain ⟨w,hw⟩ : ∃ w,Real.sqrt r*‖w‖ < ‖B w‖ := by
    by_contra! all
    exact sqrtLt.not_ge (B.opNorm_le_bound (Real.sqrt_nonneg _) all)
  let q := B w
  have qpos : 0 < ‖q‖ := (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)).trans_lt hw
  have wpos : 0 < ‖w‖ := norm_pos_iff.mpr (by rintro rfl; simp at hw)
  have qGrow : Real.sqrt r*‖q‖ < ‖B q‖ := by
    have cv := real_inner_le_norm (-(B q)) w
    rw [inner_neg_left,sk,real_inner_self_eq_norm_sq,norm_neg,neg_neg] at cv
    apply (mul_lt_mul_iff_left₀ wpos).mp
    nlinarith only [mul_lt_mul_of_pos_right hw qpos,cv]
  have qSq : 0 < inner ℝ q (T q) := by
    change 0 < inner ℝ q (-(B (B q))-(a*b^2) • q)
    rw [inner_sub_right,inner_neg_right,← sk,real_inner_self_eq_norm_sq,real_inner_smul_right,
      real_inner_self_eq_norm_sq,eqr]
    have hh := mul_self_lt_mul_self (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg q)) qGrow
    nlinarith only [hh,congrArg (fun v => v*‖q‖^2) (Real.sq_sqrt hr₀.le)]
  let S : (E × E) →L[ℝ] (E × E) := (ContinuousLinearMap.fst ℝ E E-g • ContinuousLinearMap.snd ℝ E E).prod
     (ContinuousLinearMap.snd ℝ E E)
  let C₀ := oscillatorForm a b T B
  let C := C₀.bilinearComp S S
  let L := (K:ℝ)*(2+g)
  have Lp : 0 < L := by dsimp [L]; positivity
  let μ := L⁻¹^2
  have mp : 0 < μ := by dsimp [μ]; positivity
  refine ⟨C,q,2*g,μ,⟨w,rfl⟩,?_,by positivity,mp,?_⟩
  · change 0 < oscillatorForm a b T B (q-g • (0:E),0) (q-g • (0:E),0)
    simp only [smul_zero,sub_zero]
    change 0 < b*(1+a)*inner ℝ q (T q) + 2*inner ℝ q (T _) + inner ℝ (0:E) (T _)
    simp; positivity
  intro z
  let p := z.1-g • z.2
  let y := z.2
  let v := (-b • p-a • y+B y,p)
  have iden := oscillatorForm_identity a b B sk p y
  change C₀ v (p,y)+C₀ (p,y) v=2*(‖T p‖^2+‖T y‖^2) at iden
  have SJ : S (J z)=g • (p,y)+v := by
    apply Prod.ext
    · change -(u+1) • z.1-u • z.2+B z.2-g • z.1=g • p+(-b • p-a • y+B y)
      dsimp [a,b,s,p,y]; module
    · change z.1=g • y+p
      dsimp [p,y]; abel
  have orig : ‖z‖ ≤ (2+g)*max ‖p‖ ‖y‖ := by
    have f := norm_add_le p (g • y)
    rw [norm_smul,Real.norm_eq_abs,abs_of_pos hg] at f
    have add : p+g • y=z.1 := sub_add_cancel ..
    rw [add] at f
    apply max_le
    · nlinarith only [f,le_max_left ‖p‖ ‖y‖,le_max_right ‖p‖ ‖y‖,
        mul_le_mul_of_nonneg_left (le_max_right ‖p‖ ‖y‖) hg.le,norm_nonneg p,norm_nonneg y]
    · change ‖y‖ ≤ _
      nlinarith only [le_max_right ‖p‖ ‖y‖,norm_nonneg y,
        mul_nonneg hg.le ((norm_nonneg y).trans (le_max_right ‖p‖ ‖y‖))]
  have tr : max ‖p‖ ‖y‖ ≤ (K:ℝ)*max ‖T p‖ ‖T y‖ := by
    rw [mul_max_of_nonneg _ _ kp.le]
    exact max_le_max (kBd p) (kBd y)
  have bd : ‖z‖ ≤ L*max ‖T p‖ ‖T y‖ := by
    dsimp [L]; nlinarith only [orig,mul_le_mul_of_nonneg_left tr (show 0 ≤ 2+g by linarith)]
  have sq := pow_le_pow_left₀ (mul_nonneg (inv_pos.mpr Lp).le (norm_nonneg z)) ((inv_mul_le_iff₀ Lp).mpr bd) 2
  have mm : (max ‖T p‖ ‖T y‖)^2 ≤ ‖T p‖^2+‖T y‖^2 := by
    rcases le_total ‖T p‖ ‖T y‖ with h|h
    · rw [max_eq_right h]; linarith [sq_nonneg ‖T p‖]
    · rw [max_eq_left h]; linarith [sq_nonneg ‖T y‖]
  rw [mul_pow] at sq
  change 2*g*C₀ (p,y) (p,y) + μ*‖z‖^2 ≤ C₀ (S (J z)) (p,y)+C₀ (p,y) (S (J z))
  rw [SJ]
  simp only [map_add,map_smul,ContinuousLinearMap.add_apply,ContinuousLinearMap.smul_apply,smul_eq_mul]
  dsimp only [μ]
  nlinarith only [iden,sq,mm,sq_nonneg ‖T p‖,sq_nonneg ‖T y‖]
end Growing

end PreferenceLearning
