import PreferenceLearning.WeakPreferences
import PreferenceLearning.Mixing
import PreferenceLearning.Averaging

namespace PreferenceLearning
open Finset Set
variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
private theorem mass_le_one (p : Pool ι) (i) : p.mass i ≤ 1 := by
  rw [← p.total]
  exact single_le_sum (fun j _ => (p.positive j).le) (mem_univ _)

omit [Nonempty ι] in
/-- A quadratic lower bound for KL on a finite probability simplex. -/
theorem l1_sq_le_kl (p ρ : Pool ι) :
    (∑ i, |p.mass i-ρ.mass i|)^2 ≤ 4*(Fintype.card ι:ℝ)*kl p.mass ρ := by
  have scalar {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (ua : a ≤ 1) (ub : b ≤ 1) :
      (a-b)^2 ≤ 4*(a*(Real.log a-Real.log b)-a+b) := by
    let x := Real.sqrt a
    let y := Real.sqrt b
    have hx : 0 < x := Real.sqrt_pos.2 ha
    have hy : 0 < y := Real.sqrt_pos.2 hb
    have xx : x^2 = a := Real.sq_sqrt ha.le
    have yy : y^2 = b := Real.sq_sqrt hb.le
    have ln := Real.log_le_sub_one_of_pos (div_pos hy hx)
    rw [Real.log_div hy.ne' hx.ne',Real.log_sqrt hb.le,Real.log_sqrt ha.le] at ln
    have lg : x*(Real.log b/2-Real.log a/2) ≤ y-x := by
      have h := mul_le_mul_of_nonneg_left ln hx.le
      rwa [mul_sub x (y/x),show x*(y/x)=y by field_simp,mul_one] at h
    have e : (x-y)^2 ≤ a*(Real.log a-Real.log b)-a+b := by
      nlinarith only [mul_le_mul_of_nonneg_left lg hx.le,xx,yy,
        congrArg (fun z => z*Real.log a) xx,congrArg (fun z => z*Real.log b) xx]
    have small : (x+y)^2 ≤ 4 := by
      have l : x ≤ 1 := by nlinarith
      have r : y ≤ 1 := by nlinarith
      nlinarith [mul_nonneg (show 0 ≤ 2-x-y by linarith) (show 0 ≤ 2+x+y by linarith)]
    calc
      (a-b)^2 = (x-y)^2*(x+y)^2 := by rw [← xx,← yy]; ring
      _ ≤ (x-y)^2*4 := mul_le_mul_of_nonneg_left small (sq_nonneg _)
      _ ≤ _ := by linarith
  have h := sum_le_sum (s := univ) fun i _ => scalar (p.positive i) (ρ.positive i)
    (mass_le_one p i) (mass_le_one ρ i)
  simp only [← mul_sum,sum_add_distrib,sum_sub_distrib,p.total,ρ.total,sub_add_cancel] at h
  have cs := sq_sum_le_card_mul_sum_sq (s := univ) (f := fun i => |p.mass i-ρ.mass i|)
  simp only [sq_abs,card_univ] at cs
  exact cs.trans (by unfold kl; nlinarith [mul_le_mul_of_nonneg_left h (Nat.cast_nonneg (α := ℝ) (Fintype.card ι))])

private theorem log_dist_bound {a b m : ℝ} (hm : 0 < m) (ha : m ≤ a) (hb : m ≤ b) :
    |Real.log a-Real.log b| ≤ |a-b|/m := by
  have forward (x y : ℝ) (h : x ≤ y) (hx : m ≤ x) : Real.log y-Real.log x ≤ (y-x)/m := by
    have px := hm.trans_le hx
    have py := px.trans_le h
    have logb := Real.log_le_sub_one_of_pos (div_pos py px)
    rw [Real.log_div py.ne' px.ne'] at logb
    calc
      _ ≤ y/x-1 := logb
      _ = (y-x)/x := by field_simp
      _ ≤ _ := div_le_div_of_nonneg_left (sub_nonneg.mpr h) hm hx
  rcases le_total a b with h|h
  · rw [abs_of_nonpos (sub_nonpos.mpr (Real.log_le_log (hm.trans_le ha) h)),abs_of_nonpos (sub_nonpos.mpr h),
      neg_sub,neg_sub]
    exact forward a b h ha
  · rw [abs_of_nonneg (sub_nonneg.mpr (Real.log_le_log (hm.trans_le hb) h)),abs_of_nonneg (sub_nonneg.mpr h)]
    exact forward b a h hb

private theorem response_floor (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) (i : ι) :
    ∃ m > 0, m ≤ ρ.mass i ∧ ∀ p : Pool ι, m ≤ (response ρ τ (action A p.mass)).mass i := by
  let f := fun x => (response ρ τ (action A x)).mass i
  have cf : Continuous f := by
    unfold f response softmax action
    fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  obtain ⟨x,_,hx⟩ := (isCompact_stdSimplex ℝ ι).exists_isMinOn
    ⟨ρ.mass,fun i => (ρ.positive i).le,ρ.total⟩ cf.continuousOn
  exact ⟨min (ρ.mass i) (f x),lt_min (ρ.positive i) ((response _ _ _).positive i),
    min_le_left ..,fun p => (min_le_right ..).trans (hx ⟨fun i => (p.positive i).le,p.total⟩)⟩


/-- A nonconstant baseline score in a game with Aρ = 0 gives a uniform quadratic
lower bound. The fixed reference itself witnesses the exploitability. -/
theorem mixing_lower_of_baseline (A : ι → ι → ℝ) (hsk : ∀ i j, A j i = -A i j)
    (hA : ∀ i j, |A i j| ≤ 1) (ρ ν : Pool ι) (hzero : ∀ i, action A ρ.mass i = 0)
    {i k : ι} (hne : action A ν.mass i ≠ action A ν.mass k) {τ : ℝ} (hτ : 0 < τ) :
    ∃ C > 0, ∀ ε ∈ Icc (0:ℝ) 1, ∀ p : Pool ι,
      (response ρ τ (ipoScore A ε ν p.mass)).mass = p.mass →
      C*ε^2 ≤ gain A ρ τ p.mass ρ.mass := by
  obtain ⟨mi,hi,hri,hfi⟩ := response_floor A ρ τ i
  obtain ⟨mk,hk,hrk,hfk⟩ := response_floor A ρ τ k
  let J := |action A ν.mass i-action A ν.mass k|
  have hJ : 0 < J := abs_pos.mpr (sub_ne_zero.mpr hne)
  let K := τ*(1/mi+1/mk)+2
  have hK : 0 < K := by dsimp [K]; positivity
  let N : ℝ := Fintype.card ι
  have hn : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  refine ⟨τ*(J/K)^2/(4*N),by positivity,fun ε hε p hp => ?_⟩
  let μ := mix p ν ε hε.1 hε.2
  let d := fun l => p.mass l-ρ.mass l
  let L := ∑ l, |d l|
  have hL : 0 ≤ L := sum_nonneg fun _ _ => abs_nonneg _
  have leL (j) : |d j| ≤ L := single_le_sum (fun j _ => abs_nonneg (d j)) (mem_univ _)
  have dpi := hfi μ
  have dpk := hfk μ
  change mi ≤ (response ρ τ (ipoScore A ε ν p.mass)).mass i at dpi
  change mk ≤ (response ρ τ (ipoScore A ε ν p.mass)).mass k at dpk
  rw [hp] at dpi dpk
  let l := fun j => Real.log (p.mass j)-Real.log (ρ.mass j)
  have li : |l i| ≤ L/mi := (log_dist_bound hi dpi hri).trans (div_le_div_of_nonneg_right (leL i) hi.le)
  have lk : |l k| ≤ L/mk := (log_dist_bound hk dpk hrk).trans (div_le_div_of_nonneg_right (leL k) hk.le)
  have row a : |action A p.mass a| ≤ L := by
    have eqn : action A p.mass a = ∑ j, A a j*d j := by
      simp only [d,mul_sub,sum_sub_distrib]
      change _ = action A p.mass a - action A ρ.mass a
      rw [hzero,sub_zero]
    rw [eqn]
    apply (abs_sum_le_sum_abs _ _).trans
    apply sum_le_sum
    intro j _
    rw [abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) (hA a j)
  obtain ⟨b,hb⟩ := response_log ρ τ (ipoScore A ε ν p.mass)
  rw [hp] at hb
  have score j : ipoScore A ε ν p.mass j = (1-ε)*action A p.mass j+ε*action A ν.mass j := by
    simp only [ipoScore,action,mul_add,sum_add_distrib,mul_sum]
    congr 1 <;> apply sum_congr rfl <;> intros <;> ring
  have eqn : ε*(action A ν.mass i-action A ν.mass k) =
      τ*(l i-l k)-(1-ε)*(action A p.mass i-action A p.mass k) := by
    dsimp [l]
    rw [hb,hb,score,score]
    field_simp
    ring
  have hsmall : ε*J ≤ K*L := calc
    ε*J = |ε*(action A ν.mass i-action A ν.mass k)| := by rw [abs_mul,abs_of_nonneg hε.1]
    _ ≤ |τ*(l i-l k)|+|(1-ε)*(action A p.mass i-action A p.mass k)| := by rw [eqn]; apply abs_sub
    _ ≤ τ*(L/mi+L/mk)+(1-ε)*(L+L) := by
      simp only [abs_mul,abs_of_pos hτ,abs_of_nonneg (sub_nonneg.mpr hε.2)]
      exact add_le_add (mul_le_mul_of_nonneg_left ((abs_sub ..).trans (add_le_add li lk)) hτ.le)
        (mul_le_mul_of_nonneg_left ((abs_sub ..).trans (add_le_add (row i) (row k))) (sub_nonneg.mpr hε.2))
    _ ≤ K*L := by dsimp [K]; simp only [div_eq_mul_inv,one_mul]; nlinarith [mul_nonneg hε.1 hL]
  have hlin : ε*(J/K) ≤ L := by rw [← mul_div_assoc]; exact (div_le_iff₀ hK).mpr (by linarith)
  have hsq := (pow_le_pow_left₀ (mul_nonneg hε.1 (div_nonneg hJ.le hK.le)) hlin 2).trans (l1_sq_le_kl p ρ)
  have z : ∑ j, ρ.mass j*action A p.mass j = 0 := by
    unfold action
    simp_rw [mul_sum]
    rw [sum_comm]
    calc
      _ = ∑ j, -p.mass j*action A ρ.mass j := by
        apply sum_congr rfl
        intro j _
        simp only [action,mul_sum]
        apply sum_congr rfl
        intro u _
        rw [hsk j u]; ring
      _ = _ := by simp [hzero]
  simp only [gain,z,show kl ρ.mass ρ = 0 by simp [kl],zero_sub,mul_neg,neg_neg]
  rw [div_mul_eq_mul_div,div_le_iff₀ (by positivity)]
  change (ε*(J/K))^2 ≤ 4*N*kl p.mass ρ at hsq
  nlinarith only [mul_le_mul_of_nonneg_left hsq hτ.le]


/-- A cyclic three-item block gives sharp quadratic mixing in every dimension ≥ 3,
for the prescribed reference policy and temperature. -/
theorem sharp_mixing_example (hn : 3 ≤ Fintype.card ι) (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) :
    ∃ (A : ι → ι → ℝ) (ν : Pool ι) (C : ℝ),
      Admissible (fun i j => 1/2+A i j) ∧ (∃ a b c, 0 < A a b ∧ 0 < A b c ∧ 0 < A c a) ∧
      0 < C ∧ ∀ ε ∈ Icc (0:ℝ) 1, ∃! p : Pool ι,
        (response ρ τ (ipoScore A ε ν p.mass)).mass = p.mass ∧
        C*ε^2 ≤ gap A ρ τ p.mass ∧ gap A ρ τ p.mass ≤ ε^2/(2*τ) := by
  classical
  let f := (Fintype.equivFin ι).symm
  let a := f ⟨0,by omega⟩
  let b := f ⟨1,by omega⟩
  let c := f ⟨2,by omega⟩
  have ab : a ≠ b := fun h => by have := congrArg Fin.val (f.injective h); simp at this
  have bc : b ≠ c := fun h => by have := congrArg Fin.val (f.injective h); simp at this
  have ca : c ≠ a := fun h => by have := congrArg Fin.val (f.injective h); simp at this
  let e := fun (v j : ι) => if j=v then (1:ℝ) else 0
  let edge := fun u v i j => e u i * e v j - e v i * e u j
  let A := fun i j => (ρ.mass c*edge a b i j + ρ.mass a*edge b c i j + ρ.mass b*edge c a i j)/8
  have sk i j : A j i = -A i j := by dsimp [A,edge]; ring
  have eabs u v i j : |edge u v i j| ≤ 1 := by
    dsimp [edge,e]; split_ifs <;> norm_num
  have hterm u v i j w : |ρ.mass w * edge u v i j| ≤ 1 := by
    rw [abs_mul,abs_of_pos (ρ.positive w)]
    exact (mul_le_of_le_one_right (ρ.positive w).le (eabs ..)).trans (mass_le_one ..)
  have bound i j : |A i j| ≤ 3/8 := by
    dsimp only [A]
    rw [abs_div,abs_of_pos (by norm_num : (0:ℝ) < 8)]
    gcongr
    apply (abs_add_le ..).trans
    linarith [abs_add_le (ρ.mass c*edge a b i j) (ρ.mass a*edge b c i j),
      hterm a b i j c,hterm b c i j a,hterm c a i j b]
  have hP : Admissible (fun i j => 1/2+A i j) := ⟨fun i j => by linarith [(abs_le.mp (bound i j)).1],
    fun i j => by linarith [(abs_le.mp (bound i j)).2],fun i j => by rw [sk]; ring⟩
  have cycle : 0 < A a b ∧ 0 < A b c ∧ 0 < A c a := by
    simp [A,edge,e,ab,ab.symm,bc,bc.symm,ca,ca.symm,ρ.positive]
  let δ := ρ.mass b/2
  let v := fun j => ρ.mass j + (if j=a then δ else 0) - (if j=b then δ else 0)
  have vp j : 0 < v j := by
    by_cases ja : j=a
    · subst j; simp [v,ab,δ]; linarith [ρ.positive a,ρ.positive b]
    · by_cases jb : j=b
      · subst j; simp [v,ja,δ]; linarith [ρ.positive b]
      · simpa [v,ja,jb] using ρ.positive j
  let ν : Pool ι := ⟨v,vp,by simp [v,sum_add_distrib,sum_sub_distrib,ρ.total]⟩
  have eval (w : ι → ℝ) (u : ι) : ∑ j, e u j*w j = w u := by simp [e,ite_mul]
  have evalEdge (w : ι → ℝ) u v i :
      ∑ j, edge u v i j*w j = e u i*w v-e v i*w u := by
    simp only [edge,sub_mul,sum_sub_distrib,mul_assoc,← mul_sum,eval]
  have row (w : ι → ℝ) (i : ι) : action A w i =
      (ρ.mass c*(e a i*w b-e b i*w a) + ρ.mass a*(e b i*w c-e c i*w b) +
       ρ.mass b*(e c i*w a-e a i*w c))/8 := by
    simp only [action,A,div_mul_eq_mul_div,← sum_div,add_mul,sum_add_distrib,mul_assoc,← mul_sum,evalEdge]
  have z i : action A ρ.mass i = 0 := by rw [row]; ring
  have diff : action A ν.mass a ≠ action A ν.mass c := by
    simp [row,ν,v,δ,e,ab,ab.symm,bc.symm,ca,ca.symm]
    nlinarith [mul_pos (ρ.positive a) (ρ.positive b),sq_pos_of_pos (ρ.positive b),mul_pos (ρ.positive b) (ρ.positive c)]
  obtain ⟨C,hC,lower⟩ := mixing_lower_of_baseline A sk
    (fun i j => (bound i j).trans (by norm_num)) ρ ν z diff hτ
  refine ⟨A,ν,C,hP,⟨a,b,c,cycle⟩,hC,fun ε hε => ?_⟩
  obtain ⟨p,hp,up⟩ := ipo_fixed_point ρ ν hτ ε A sk
  have simple (v : Pool ι) : v.mass ∈ stdSimplex ℝ ι := ⟨fun i => (v.positive i).le,v.total⟩
  have greatest := regularized_gap A sk ρ hτ (simple p)
  rw [← gap_eq_kl A sk ρ hτ (simple p)] at greatest
  obtain ⟨q,hq,he⟩ := greatest.1
  refine ⟨p,⟨hp,(lower ε hε p hp).trans (greatest.2 ⟨ρ.mass,simple ρ,rfl⟩),?_⟩,fun q hq => up q hq.1⟩
  rw [← he]
  exact mixed_ipo_gap_bound A sk (fun i j => (bound i j).trans (by norm_num)) ρ ν p hτ hp hq

end PreferenceLearning
