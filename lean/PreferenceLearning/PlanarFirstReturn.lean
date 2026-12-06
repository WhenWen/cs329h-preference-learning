import PreferenceLearning.PlanarMultiplier

namespace PreferenceLearning.Planar
open Set Filter Metric MeasureTheory
open scoped Topology

/-- Intersect a smooth two-parameter family with its initial section near
one transverse crossing. The implicit equation solves simultaneously for the
crossing time and the section coordinate. -/
private theorem crossing_germ (X : Point → Point) {T : ℝ}
    (hT : ContDiffAt ℝ 2 X (T,0)) (h0 : ContDiffAt ℝ 2 X (0,0))
    (closed : X (T,0)=X (0,0))
    (transverse : signedArea (fderiv ℝ X (T,0) (1,0)) (fderiv ℝ X (0,0) (0,1)) ≠ 0) :
    ∃ K : ℝ → Point, K 0 = (T,0) ∧ ContDiffAt ℝ 2 K 0 ∧
      (∀ᶠ s in 𝓝 0, X ((K s).1,s)=X (0,(K s).2)) ∧
      ∀ᶠ v : ℝ × Point in 𝓝 (0,(T,0)), X (v.2.1,v.1)=X (0,v.2.2) ↔ K v.1=v.2 := by
  let F := fun v : ℝ × Point => X (v.2.1,v.1)-X (0,v.2.2)
  let base : ℝ × Point := (0,(T,0))
  let i := ContinuousLinearMap.inr ℝ ℝ Point
  let π := (ContinuousLinearMap.fst ℝ ℝ ℝ ∘L ContinuousLinearMap.snd ℝ ℝ Point).prod (ContinuousLinearMap.fst ℝ ℝ Point)
  let σ := (0 : (ℝ × Point) →L[ℝ] ℝ).prod (ContinuousLinearMap.snd ℝ ℝ ℝ ∘L ContinuousLinearMap.snd ℝ ℝ Point)
  have c : ContDiffAt ℝ 2 F base :=
    (hT.comp base π.contDiff.contDiffAt).sub (h0.comp base σ.contDiff.contDiffAt)
  have der : fderiv ℝ F base =
      (fderiv ℝ X (T,0) ∘L π) - (fderiv ℝ X (0,0) ∘L σ) :=
    (((hT.differentiableAt (by norm_num)).hasFDerivAt.comp base π.hasFDerivAt).sub
      ((h0.differentiableAt (by norm_num)).hasFDerivAt.comp base σ.hasFDerivAt)).fderiv
  let L := fderiv ℝ F base ∘L i
  let a := fderiv ℝ X (T,0) (1,0)
  let b := fderiv ℝ X (0,0) (0,1)
  have lin (v : Point) : L v=v.1 • a-v.2 • b := by
    dsimp only [L]
    rw [der]
    change fderiv ℝ X (T,0) (v.1,0)-fderiv ℝ X (0,0) (0,v.2)=_
    rw [show (v.1,0)=v.1 • ((1,0):Point) by ext <;> simp,
      show (0,v.2)=v.2 • ((0,1):Point) by ext <;> simp,map_smul,map_smul]
  have inj : Function.Injective L := by
    apply (injective_iff_map_eq_zero L.toLinearMap).mpr
    intro v hv
    have he := sub_eq_zero.mp ((lin v).symm.trans hv)
    have x := congrArg Prod.fst he
    have y := congrArg Prod.snd he
    change v.1*a.1=v.2*b.1 at x
    change v.1*a.2=v.2*b.2 at y
    have det : a.1*b.2-a.2*b.1 ≠ 0 := transverse
    apply Prod.ext
    · apply (mul_right_inj' det).mp
      change (a.1*b.2-a.2*b.1)*v.1=(a.1*b.2-a.2*b.1)*0
      linear_combination b.2*x-b.1*y
    · apply (mul_right_inj' det).mp
      change (a.1*b.2-a.2*b.1)*v.2=(a.1*b.2-a.2*b.1)*0
      linear_combination a.2*x-a.1*y
  have inv : L.IsInvertible :=
    ⟨(LinearEquiv.ofBijective L.toLinearMap ⟨inj,LinearMap.surjective_of_injective inj⟩).toContinuousLinearEquiv,rfl⟩
  let K := c.implicitFunction (by norm_num) inv
  have eq0 : F base=0 := sub_eq_zero.mpr closed
  refine ⟨K,c.implicitFunction_apply_self (by norm_num) inv,
    c.contDiffAt_implicitFunction (by norm_num) inv,?_,?_⟩
  · filter_upwards [c.eventually_apply_implicitFunction (by norm_num) inv] with s hs
    exact sub_eq_zero.mp (hs.trans eq0)
  · filter_upwards [c.eventually_apply_eq_iff_implicitFunction (by norm_num) inv] with v hv
    rw [← hv,eq0]; exact sub_eq_zero.symm

/-- An attracting return multiplier contracts both sides of the local
section and preserves the sign of each section coordinate. -/
theorem attracting_section_iterates (R : ℝ → ℝ) (h0 : R 0=0) {m : ℝ} (hm : m ∈ Ioo (0:ℝ) 1)
    (d : HasDerivAt R m 0) :
    ∃ r > 0, ∃ q ∈ Ioo (0:ℝ) 1, ∀ s, |s| < r →
      (∀ n : ℕ, |R^[n] s| ≤ q^n*|s| ∧ (0 < s*s → 0 < (R^[n] s)*s)) ∧
      Tendsto (fun n : ℕ => R^[n] s) atTop (𝓝 0) := by
  let η := min m (1-m)/2
  have ep : 0 < η := half_pos (lt_min hm.1 (sub_pos.mpr hm.2))
  have me : η < m := (half_lt_self (lt_min hm.1 (sub_pos.mpr hm.2))).trans_le (min_le_left ..)
  have se : η < 1-m := (half_lt_self (lt_min hm.1 (sub_pos.mpr hm.2))).trans_le (min_le_right ..)
  let q := m+η
  have qp : q ∈ Ioo (0:ℝ) 1 := ⟨add_pos hm.1 ep,by dsimp [q]; linarith⟩
  obtain ⟨r,hr,small⟩ := Metric.eventually_nhds_iff.mp (d.hasFDerivAt.isLittleO.bound ep)
  have rem (s : ℝ) (hs : |s| < r) : |R s-m*s| ≤ η*|s| := by
    simpa [h0,mul_comm] using small (y := s) (by simpa [Real.dist_eq] using hs)
  have contr (s : ℝ) (hs : |s| < r) : |R s| ≤ q*|s| := by
    have tr := abs_sub_le (R s) (m*s) 0
    rw [sub_zero,sub_zero,abs_mul,abs_of_pos hm.1] at tr
    dsimp only [q]; nlinarith only [rem s hs,tr]
  have sgn (s : ℝ) (hs : |s| < r) : (0 < s → 0 < R s) ∧ (s < 0 → R s < 0) := by
    have err := abs_le.mp (rem s hs)
    constructor
    · intro h; rw [abs_of_pos h] at err
      nlinarith only [err.1,mul_pos (sub_pos.mpr me) h]
    · intro h; rw [abs_of_neg h] at err
      nlinarith only [err.2,mul_neg_of_pos_of_neg (sub_pos.mpr me) h]
  refine ⟨r,hr,q,qp,fun s hs => ?_⟩
  have iter (n : ℕ) : |R^[n] s| ≤ q^n*|s| := by
    induction n with
    | zero => simp
    | succ n ih =>
      have h := pow_le_one₀ qp.1.le qp.2.le (n := n)
      have smallN := ih.trans (mul_le_of_le_one_left (abs_nonneg _) h)
      rw [pow_succ',Function.iterate_succ_apply',mul_assoc]
      exact (contr _ (smallN.trans_lt hs)).trans (mul_le_mul_of_nonneg_left ih qp.1.le)
  have inside n : |R^[n] s| < r := (iter n).trans_lt ((mul_le_of_le_one_left (abs_nonneg _)
    (pow_le_one₀ qp.1.le qp.2.le)).trans_lt hs)
  have sign n : (0 < s → 0 < R^[n] s) ∧ (s < 0 → R^[n] s < 0) := by
    induction n with
    | zero => exact ⟨id,id⟩
    | succ n ih =>
      rw [Function.iterate_succ_apply']; exact ⟨(sgn _ (inside n)).1 ∘ ih.1,(sgn _ (inside n)).2 ∘ ih.2⟩
  constructor
  · intro n
    constructor
    · exact iter n
    · intro h
      rcases lt_trichotomy s 0 with he|he|he
      · exact mul_pos_of_neg_of_neg ((sign n).2 he) he
      · simp [he] at h
      · exact mul_pos ((sign n).1 he) he
  · apply tendsto_zero_iff_norm_tendsto_zero.mpr
    apply squeeze_zero (fun _ => norm_nonneg _) iter
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one qp.1.le qp.2).mul_const |s|

/-- The first return to a sufficiently short transverse section of a smooth
solution family is a local C² map. The exclusion covers the whole open time
interval between departure and return, including both endpoints' germs. -/
theorem first_return_on_section (f : Point → Point) (X : Point → Point)
    (hX : ∀ t : ℝ, ContDiffAt ℝ 2 X (t,0))
    (hf : ∀ t : ℝ, ContDiffAt ℝ 1 f (X (t,0)))
    (hODE : ∀ t : ℝ, (fun z => fderiv ℝ X z (1,0)) =ᶠ[𝓝 (t,0)] fun z => f (X z))
    {T : ℝ} (hT : 0 < T) (period : X (T,0)=X (0,0))
    (first : ∀ t ∈ Ioo 0 T, X (t,0) ≠ X (0,0))
    (transverse : signedArea (f (X (0,0))) (fderiv ℝ X (0,0) (0,1)) ≠ 0) :
    ∃ time R : ℝ → ℝ, time 0=T ∧ R 0=0 ∧ ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      (∀ᶠ s in 𝓝 0, X (time s,s)=X (0,R s)) ∧
      (∃ r > 0, ∀ s, |s| < r → 0 < time s ∧
        ∀ t ∈ Ioo 0 (time s), ∀ v, |v| < r → X (t,s) ≠ X (0,v)) ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence f (X (t,0)))) 0 := by
  have tangent t := (hODE t).eq_of_nhds
  obtain ⟨K,k0,kSmooth,kEq,kUnique⟩ := crossing_germ X (hX T) (hX 0) period (by
    rwa [tangent T,period])
  obtain ⟨A,a0,aSmooth,aEq,aUnique⟩ := crossing_germ X (hX 0) (hX 0) rfl (by
    rwa [tangent 0])
  let time := fun s => (K s).1
  let R := fun s => (K s).2
  have time0 : time 0=T := congrArg Prod.fst k0
  have R0 : R 0=0 := congrArg Prod.snd k0
  have smt : ContDiffAt ℝ 2 time 0 := kSmooth.fst
  have smr : ContDiffAt ℝ 2 R 0 := kSmooth.snd
  have trivialAtZero : ∀ᶠ s : ℝ in 𝓝 0, A s=(0,s) := by
    let h : ℝ → ℝ × Point := fun s => (s,(0,s))
    have hc : Continuous h := by dsimp [h]; fun_prop
    filter_upwards [hc.continuousAt (x := 0) aUnique] with s hs
    exact hs.mp rfl
  let noHit (v : Point) (t : ℝ) := t ∈ Ioo 0 (time v.1) → X (t,v.1) ≠ X (0,v.2)
  have uniform : ∀ᶠ v in 𝓝 ((0,0):Point), ∀ t ∈ Icc 0 (T+1), noHit v t := by
    apply isCompact_Icc.eventually_forall_of_forall_eventually
    intro t ht
    let args := fun z : Point × ℝ => (z.1.1,(z.2,z.1.2))
    have carg : Continuous args := by dsimp [args]; fun_prop
    rcases eq_or_lt_of_le ht.1 with h|htp
    · subst t
      have U := carg.continuousAt (x := ((0,0),0)) aUnique
      have V := (continuous_fst.comp continuous_fst).continuousAt (x := (((0,0):Point),(0:ℝ))) trivialAtZero
      filter_upwards [U,V] with z hu hv
      intro on hits
      have eq := (hu.mp hits)
      change A z.1.1=(z.2,z.1.2) at eq
      change A z.1.1=(0,z.1.1) at hv
      rw [hv] at eq
      exact on.1.ne (congrArg Prod.fst eq)
    · rcases lt_trichotomy t T with less|equal|greater
      · have cx : ContinuousAt (fun z : Point × ℝ => X (z.2,z.1.1)) ((0,0),t) :=
          (hX t).continuousAt.comp (f := fun z : Point × ℝ => (z.2,z.1.1)) (by fun_prop)
        have cy : ContinuousAt (fun z : Point × ℝ => X (0,z.1.2)) ((0,0),t) :=
          (hX 0).continuousAt.comp (f := fun z : Point × ℝ => (0,z.1.2)) (by fun_prop)
        have nz := (cx.sub cy).eventually_ne (sub_ne_zero.mpr (first t ⟨htp,less⟩))
        filter_upwards [nz] with z hz
        exact fun _ => sub_ne_zero.mp hz
      · subst t
        filter_upwards [carg.continuousAt (x := ((0,0),T)) kUnique] with z hz
        intro mem hitt
        have eq := hz.mp hitt
        change K z.1.1=(z.2,z.1.2) at eq
        exact mem.2.ne (congrArg Prod.fst eq).symm
      · have ctime : ContinuousAt (fun z : Point × ℝ => time z.1.1) ((0,0),t) := smt.continuousAt.comp (x := ((0,0),t)) (f := fun z : Point × ℝ => z.1.1) (by fun_prop)
        have past : ∀ᶠ z : Point × ℝ in 𝓝 ((0,0),t), time z.1.1 < z.2 :=
          ctime.eventually_lt continuousAt_snd (by simpa [time0] using greater)
        filter_upwards [past] with z hz
        exact fun mem => False.elim (mem.2.not_gt hz)
  have plus : ∀ᶠ s in 𝓝 0, 0 < time s ∧ time s < T+1 :=
    smt.continuousAt (Ioo_mem_nhds (time0 ▸ hT) (by rw [time0]; linarith))
  have all := uniform.and ((continuous_fst.continuousAt (x := ((0,0):Point))) plus)
  obtain ⟨r,hr,ball⟩ := Metric.eventually_nhds_iff.mp all
  refine ⟨time,R,time0,R0,smt,smr,kEq,⟨r,hr,fun s hs => ?_⟩,?_⟩
  · have near (v : ℝ) (hv : |v| < r) : dist ((s,v):Point) (0,0) < r := by
      change max (dist s 0) (dist v 0)<r
      simpa [Real.dist_eq] using max_lt hs hv
    refine ⟨(ball (near 0 (by simpa using hr))).2.1,fun t ht v hv eq => ?_⟩
    have h := ball (near v hv)
    exact h.1 t ⟨ht.1.le,(ht.2.trans h.2.2).le⟩ ht eq
  · rw [← time0]
    exact section_return_derivative f X hX hf hODE time R
      (smt.differentiableAt (by norm_num)) (smr.differentiableAt (by norm_num)) R0 kEq transverse


/-- A local first return to the open section parametrized by s ↦ X(0,s).
The source interval can be smaller than the target section. Every earlier
positive time misses the entire target section. -/
def IsFirstSectionReturn (X : Point → Point) (T : ℝ) (time R : ℝ → ℝ) : Prop :=
  time 0=T ∧ R 0=0 ∧ ∃ b > 0, ∃ a > 0, a ≤ b ∧ ∀ s, |s| < a →
    0 < time s ∧ |R s| < b ∧ X (time s,s)=X (0,R s) ∧
    ∀ t ∈ Ioo 0 (time s), ∀ v, |v| < b → X (t,s) ≠ X (0,v)

/-- A regular prime periodic trajectory of a smooth solution family has an
actual transverse first return. Its derivative is the divergence multiplier. -/
theorem exists_first_section_return (f : Point → Point) (X : Point → Point)
    (hX : ∀ t : ℝ, ContDiffAt ℝ 2 X (t,0))
    (hf : ∀ t : ℝ, ContDiffAt ℝ 1 f (X (t,0)))
    (hODE : ∀ t : ℝ, (fun z => fderiv ℝ X z (1,0)) =ᶠ[𝓝 (t,0)] fun z => f (X z))
    {T : ℝ} (hT : 0 < T) (period : X (T,0)=X (0,0))
    (first : ∀ t ∈ Ioo 0 T, X (t,0) ≠ X (0,0))
    (transverse : signedArea (f (X (0,0))) (fderiv ℝ X (0,0) (0,1)) ≠ 0) :
    ∃ time R : ℝ → ℝ, IsFirstSectionReturn X T time R ∧
      ContDiffAt ℝ 2 time 0 ∧ ContDiffAt ℝ 2 R 0 ∧
      HasDerivAt R (Real.exp (∫ t in (0:ℝ)..T, divergence f (X (t,0)))) 0 := by
  obtain ⟨time,R,t0,r0,ct,cr,eq,⟨b,hb,first⟩,dr⟩ :=
    first_return_on_section f X hX hf hODE hT period first transverse
  have near : ∀ᶠ s in 𝓝 0, |R s| < b := cr.continuousAt.abs.eventually_lt continuousAt_const
    (by simpa [r0] using hb)
  obtain ⟨a,ha,small⟩ := Metric.eventually_nhds_iff.mp (near.and eq)
  refine ⟨time,R,⟨t0,r0,b,hb,min a b,lt_min ha hb,min_le_right ..,fun s hs => ?_⟩,ct,cr,dr⟩
  have inside := first s (hs.trans_le (min_le_right ..))
  have h := small (y := s) (by simpa [Real.dist_eq] using hs.trans_le (min_le_left ..))
  exact ⟨inside.1,h.1,h.2,inside.2⟩

end PreferenceLearning.Planar
