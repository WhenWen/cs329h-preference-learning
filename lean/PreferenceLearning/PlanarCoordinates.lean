import PreferenceLearning.FitCalculus

namespace PreferenceLearning.Planar
open Finset Set Filter
open scoped Topology ContDiff

abbrev Items := Fin 3
abbrev Point := ℝ × ℝ

def cyclicProb (P : Items → Items → ℝ) : Items → ℝ := ![P 1 2,P 2 0,P 0 1]

def rewardCoords (r : Items → ℝ) : Point := (4*(r 0-r 2),4*(r 1-r 2))

noncomputable def edgeScores (w : Point) : Items → ℝ :=
  ![Real.sigmoid w.2,Real.sigmoid (-w.1),Real.sigmoid (w.1-w.2)]

noncomputable def logOdds (p : ℝ) := Real.log p-Real.log (1-p)

private theorem logOdds_sigmoid (x : ℝ) : logOdds (Real.sigmoid x)=x := by
  have he := Real.sigmoid_mul_rexp_neg x
  rw [Real.sigmoid_neg] at he
  unfold logOdds
  rw [← he,Real.log_mul (Real.sigmoid_pos _).ne' (Real.exp_pos _).ne',Real.log_exp]
  ring

private theorem logOdds_inc : StrictMonoOn logOdds (Ioo 0 1) := by
  intro a ha b hb hab
  exact sub_lt_sub (Real.log_lt_log ha.1 hab) (Real.log_lt_log (sub_pos.mpr hb.2) (by linarith))

private theorem edgeScores_fit (r : Items → ℝ) (i : Items) :
    edgeScores (rewardCoords r) i = cyclicProb (fun a b => link (r a-r b)) i := by
  fin_cases i <;> simp [rewardCoords,edgeScores,cyclicProb,link,Real.sigmoid_def] <;> ring_nf

/-- The fitted cyclic residual is parallel to the opponent distribution. Its scalar
is recovered from the three residuals, and its sign is determined by the input log odds. -/
theorem scalar_residual (P : Items → Items → ℝ) (hP : Admissible P) (μ : Pool Items)
    (r : Items → ℝ) (hr : IsFit P μ r) :
    let a := cyclicProb P
    let s := edgeScores (rewardCoords r)
    let k := ∑ i, (s i-a i)
    (∀ i, s i = a i+k*μ.mass i) ∧ (∑ i, logOdds (s i))=0 ∧
      (0 < k ↔ (∑ i,logOdds (a i)) < 0) ∧ (k < 0 ↔ 0 < ∑ i,logOdds (a i)) := by
  intro a s k
  let T := fun i j => link (r i-r j)-P i j
  have sk i j : T j i = -T i j := by
    dsimp [T]; rw [show r j-r i = -(r i-r j) by ring,link_neg]; linarith [hP.reciprocal i j]
  have zero i : T i i = 0 := by linarith [sk i i]
  have row i : ∑ j, μ.mass j*T i j = 0 := by simp [T,mul_sub,sum_sub_distrib,hr i,win]
  have first := row 0
  have second := row 1
  rw [Fin.sum_univ_three,zero,sk 2 0] at first
  rw [Fin.sum_univ_three,zero,sk 0 1] at second
  let K := T 0 1/μ.mass 2
  have edge : ∀ i, s i-a i = K*μ.mass i := by
    intro i
    rw [show s i = _ from edgeScores_fit r i]
    fin_cases i <;> dsimp [cyclicProb,a,K] <;> change T _ _ = _ <;>
      field_simp [(μ.positive 2).ne'] <;> linarith
  have sumK : k=K := by simp only [k,edge,← mul_sum,μ.total,mul_one]
  have scal i : s i = a i+k*μ.mass i := by rw [sumK]; linarith [edge i]
  have logs : ∑ i, logOdds (s i) = 0 := by
    simp [s,edgeScores,Fin.sum_univ_three,logOdds_sigmoid]; ring
  have validA i : a i ∈ Set.Ioo 0 1 := by fin_cases i <;> exact ⟨hP.pos ..,hP.lt_one ..⟩
  have validS i : s i ∈ Set.Ioo 0 1 := by fin_cases i <;> exact ⟨Real.sigmoid_pos _,Real.sigmoid_lt_one _⟩
  have signs (h : 0 < k) : (∑ i,logOdds (a i)) < 0 := by
    rw [← logs]
    apply sum_lt_sum_of_nonempty univ_nonempty
    intro i _
    exact logOdds_inc (validA i) (validS i) (by linarith [scal i,mul_pos h (μ.positive i)])
  have signs' (h : k < 0) : 0 < ∑ i,logOdds (a i) := by
    rw [← logs]
    apply sum_lt_sum_of_nonempty univ_nonempty
    intro i _
    exact logOdds_inc (validS i) (validA i) (by linarith [scal i,mul_neg_of_neg_of_pos h (μ.positive i)])
  have zeroCase (h : k=0) : (∑ i,logOdds (a i))=0 := by simpa [scal,h] using logs
  refine ⟨scal,logs,⟨signs,fun h => ?_⟩,⟨signs',fun h => ?_⟩⟩
  · rcases lt_trichotomy k 0 with ht|hz|ht
    · linarith [signs' ht]
    · linarith [zeroCase hz]
    · exact ht
  · rcases lt_trichotomy k 0 with ht|hz|ht
    · exact ht
    · linarith [zeroCase hz]
    · linarith [signs ht]


/-- For three items, exact Bradley–Terry preferences are equivalent to vanishing
cyclic log odds. This identifies the exceptional case in the reward chart. -/
theorem exact_iff_logOdds (P : Items → Items → ℝ) (hP : Admissible P) :
    (∃ r : Items → ℝ, ∀ i j, link (r i-r j)=P i j) ↔ ∑ i,logOdds (cyclicProb P i)=0 := by
  let a := cyclicProb P
  constructor
  · rintro ⟨r,hr⟩
    simp only [Fin.sum_univ_three,cyclicProb,Matrix.cons_val_zero,Matrix.cons_val_one,← hr]
    change logOdds (Real.sigmoid (4*(r 1-r 2)))+logOdds (Real.sigmoid (4*(r 2-r 0)))+
      logOdds (Real.sigmoid (4*(r 0-r 1)))=0
    simp only [logOdds_sigmoid]; ring
  · intro hz
    let r : Items → ℝ := ![-logOdds (a 1)/4,logOdds (a 0)/4,0]
    have ha i : a i ∈ Set.Ioo 0 1 := by fin_cases i <;> exact ⟨hP.pos ..,hP.lt_one ..⟩
    have valid i : edgeScores (rewardCoords r) i ∈ Set.Ioo 0 1 := by
      fin_cases i <;> exact ⟨Real.sigmoid_pos _,Real.sigmoid_lt_one _⟩
    change (∑ i,logOdds (a i))=0 at hz
    rw [Fin.sum_univ_three] at hz
    have ee i : edgeScores (rewardCoords r) i = a i := by
      apply logOdds_inc.injOn (valid i) (ha i)
      fin_cases i <;> simp [edgeScores,rewardCoords,r,logOdds_sigmoid] <;> linarith
    let T := fun i j => link (r i-r j)-P i j
    have sk i j : T j i = -T i j := by
      dsimp [T]; rw [show r j-r i = -(r i-r j) by ring,link_neg]; linarith [hP.reciprocal i j]
    have diag i : T i i=0 := by linarith [sk i i]
    simp only [edgeScores_fit] at ee
    have e0 : T 1 2=0 := sub_eq_zero.mpr (ee 0)
    have e1 : T 2 0=0 := sub_eq_zero.mpr (ee 1)
    have e2 : T 0 1=0 := sub_eq_zero.mpr (ee 2)
    refine ⟨r,fun i j => sub_eq_zero.mp ?_⟩
    change T i j = 0
    fin_cases i <;> fin_cases j <;> simp [diag,e0,e1,e2,sk 2 0,sk 0 1,sk 1 2]

def triangle : Set Point := {p | 0 < p.1 ∧ 0 < p.2 ∧ 0 < 1-p.1-p.2}

def masses (p : Point) : Items → ℝ := ![p.1,p.2,1-p.1-p.2]

private theorem masses_total (p : Point) : ∑ i, masses p i = 1 := by
  simp [masses,Fin.sum_univ_three]

private theorem masses_pos {p : Point} (h : p ∈ triangle) (i : Items) : 0 < masses p i := by
  fin_cases i
  exacts [h.1,h.2.1,h.2.2]

private noncomputable def poolAt (p : Point) : Pool Items := by
  classical
  exact if h : p ∈ triangle then ⟨masses p,masses_pos h,masses_total p⟩ else softmax (fun _ => 0)

private theorem poolAt_mass {p : Point} (h : p ∈ triangle) : (poolAt p).mass = masses p := by
  simp [poolAt,h]

private noncomputable def fitted (P : Items → Items → ℝ) (hP : Admissible P) (p : Point) :=
  (weighted_ranking P hP (poolAt p)).exists.choose

noncomputable def toReward (P : Items → Items → ℝ) (hP : Admissible P) (p : Point) : Point :=
  rewardCoords (fitted P hP p)

noncomputable def residual (P : Items → Items → ℝ) (w : Point) (i : Items) :=
  edgeScores w i-cyclicProb P i

noncomputable def residualSum (P : Items → Items → ℝ) (w : Point) := ∑ i,residual P w i

noncomputable def toPoolCoords (P : Items → Items → ℝ) (w : Point) : Point :=
  (residual P w 0/residualSum P w,residual P w 1/residualSum P w)

def rewardDomain (P : Items → Items → ℝ) : Set Point :=
  {w | (∀ i,0 < residual P w i) ∨ (∀ i,residual P w i < 0)}

private theorem triangle_open : IsOpen triangle := by
  apply IsOpen.inter (isOpen_lt continuous_const continuous_fst)
  exact (isOpen_lt continuous_const continuous_snd).inter (isOpen_lt continuous_const (continuous_const.sub continuous_fst |>.sub continuous_snd))

private theorem fitFromResidual (P : Items → Items → ℝ) (hP : Admissible P) (p : Pool Items)
    (r : Items → ℝ) (k : ℝ) (he : ∀ i, residual P (rewardCoords r) i = k*p.mass i) :
    IsFit P p r := by
  let T := fun i j => link (r i-r j)-P i j
  have sk i j : T j i = -T i j := by
    dsimp [T]; rw [show r j-r i = -(r i-r j) by ring,link_neg]; linarith [hP.reciprocal i j]
  have z i : T i i = 0 := by linarith [sk i i]
  have e i := he i
  simp only [residual,edgeScores_fit] at e
  have e0 : T 1 2 = k*p.mass 0 := e 0
  have e1 : T 2 0 = k*p.mass 1 := e 1
  have e2 : T 0 1 = k*p.mass 2 := e 2
  intro i
  apply sub_eq_zero.mp
  change (∑ j, p.mass j*link (r i-r j))-(∑ j,p.mass j*P i j)=0
  simp only [← sum_sub_distrib,← mul_sub]
  change ∑ j, p.mass j*T i j = 0
  rw [Fin.sum_univ_three]
  fin_cases i <;> simp [z,sk 2 0,sk 0 1,sk 1 2,e0,e1,e2] <;> ring

private theorem edge_smooth (i : Items) : ContDiff ℝ ∞ (fun w => edgeScores w i) := by
  fin_cases i <;> dsimp [edgeScores,Real.sigmoid_def] <;> fun_prop (disch := intros; positivity)

private theorem residual_smooth (P : Items → Items → ℝ) (i : Items) :
    ContDiff ℝ ∞ (fun w => residual P w i) := (edge_smooth i).sub contDiff_const

private theorem domain_open (P : Items → Items → ℝ) : IsOpen (rewardDomain P) := by
  have plus : IsOpen {w | ∀ i,0 < residual P w i} := by
    simp only [Set.setOf_forall]
    exact isOpen_iInter_of_finite fun i => isOpen_lt continuous_const (residual_smooth P i).continuous
  have minus : IsOpen {w | ∀ i,residual P w i < 0} := by
    simp only [Set.setOf_forall]
    exact isOpen_iInter_of_finite fun i => isOpen_lt (residual_smooth P i).continuous continuous_const
  exact plus.union minus

private theorem mass_smooth : ContDiff ℝ ∞ masses := by
  apply contDiff_pi.mpr
  intro i
  fin_cases i <;> dsimp [masses] <;> fun_prop

private theorem forward_smooth (P : Items → Items → ℝ) (hP : Admissible P) {p : Point} (hp : p ∈ triangle) :
    ContDiffAt ℝ ∞ (fitted P hP) p := by
  let r := fitted P hP p
  have spec := (weighted_ranking P hP (poolAt p)).exists.choose_spec
  obtain ⟨g,hg,_,he,_⟩ := fit_smooth_implicit hP (poolAt p) r spec.2.2.1 spec.1
  rw [poolAt_mass hp] at hg he
  apply (hg.comp p mass_smooth.contDiffAt).congr_of_eventuallyEq
  filter_upwards [triangle_open.mem_nhds hp,mass_smooth.continuous.continuousAt.tendsto.eventually he] with y hy hgy
  have sy := (weighted_ranking P hP (poolAt y)).exists.choose_spec
  exact centered_fit_unique sy.2.2.1 (hgy.2 _ (poolAt_mass hy)) sy.1 hgy.1

private theorem reverse_data {P : Items → Items → ℝ} {w : Point} (hw : w ∈ rewardDomain P) :
    residualSum P w ≠ 0 ∧ toPoolCoords P w ∈ triangle ∧
      ∀ i,masses (toPoolCoords P w) i = residual P w i/residualSum P w := by
  let k := residualSum P w
  have hk : k ≠ 0 := by
    rcases hw with h|h
    · exact (sum_pos (fun i _ => h i) univ_nonempty).ne'
    · exact (sum_neg (fun i _ => h i) univ_nonempty).ne
  have pos i : 0 < residual P w i/k := by
    rcases hw with h|h
    · exact div_pos (h i) (sum_pos (fun j _ => h j) univ_nonempty)
    · exact div_pos_of_neg_of_neg (h i) (sum_neg (fun j _ => h j) univ_nonempty)
  have sum : ∑ i, residual P w i/k=1 := by rw [← sum_div]; exact div_self hk
  rw [Fin.sum_univ_three] at sum
  have last : 1-residual P w 0/k-residual P w 1/k = residual P w 2/k := by linarith
  refine ⟨hk,⟨pos 0,pos 1,last ▸ pos 2⟩,fun i => ?_⟩
  fin_cases i
  exacts [rfl,rfl,last]

/-- Reward differences are global smooth coordinates on the three-item simplex
whenever the cyclic log odds do not sum to zero. The inverse is explicit on an
open reward domain. -/
theorem reward_coordinate_diffeomorphism (P : Items → Items → ℝ) (hP : Admissible P)
    (hn : (∑ i,logOdds (cyclicProb P i)) ≠ 0) :
    IsOpen triangle ∧ IsOpen (rewardDomain P) ∧
    MapsTo (toReward P hP) triangle (rewardDomain P) ∧ MapsTo (toPoolCoords P) (rewardDomain P) triangle ∧
    LeftInvOn (toPoolCoords P) (toReward P hP) triangle ∧ LeftInvOn (toReward P hP) (toPoolCoords P) (rewardDomain P) ∧
    ContDiffOn ℝ ∞ (toReward P hP) triangle ∧ ContDiffOn ℝ ∞ (toPoolCoords P) (rewardDomain P) := by
  have data (p : Point) : (∀ i,residual P (toReward P hP p) i = residualSum P (toReward P hP p)*(poolAt p).mass i) ∧
      residualSum P (toReward P hP p) ≠ 0 := by
    obtain ⟨h,_,h1,h2⟩ := scalar_residual P hP (poolAt p) (fitted P hP p) (weighted_ranking P hP (poolAt p)).exists.choose_spec.2.2.1
    refine ⟨fun i => sub_eq_iff_eq_add'.mpr (h i),?_⟩
    rcases lt_or_gt_of_ne hn with hh|hh
    · exact (h1.mpr hh).ne'
    · exact (h2.mpr hh).ne
  refine ⟨triangle_open,domain_open P,?_,fun _ hw => (reverse_data hw).2.1,?_,?_,?_,?_⟩
  · intro p _
    rcases lt_or_gt_of_ne (data p).2 with hn|hn
    · exact Or.inr fun i => (data p).1 i ▸ mul_neg_of_neg_of_pos hn ((poolAt p).positive i)
    · exact Or.inl fun i => (data p).1 i ▸ mul_pos hn ((poolAt p).positive i)
  · intro p hp
    apply Prod.ext <;> simp [toPoolCoords,(data p).1,poolAt_mass hp,masses,(data p).2]
  · intro w hw
    obtain ⟨hk,hp,he⟩ := reverse_data hw
    let v : Items → ℝ := ![w.1/4,w.2/4,0]
    have co : rewardCoords v = w := by ext <;> simp [rewardCoords,v] <;> ring
    have fit := fitFromResidual P hP (poolAt (toPoolCoords P w)) v (residualSum P w) (fun i => by
      rw [co,poolAt_mass hp,he]; field_simp)
    obtain ⟨c,hc⟩ := fit_unique_mod_constant (weighted_ranking P hP (poolAt (toPoolCoords P w))).exists.choose_spec.2.2.1 fit
    change rewardCoords (fitted P hP (toPoolCoords P w)) = w
    trans rewardCoords v
    · have hfit j : fitted P hP (toPoolCoords P w) j = v j+c := hc j
      ext <;> simp [rewardCoords,hfit]
    · exact co
  · intro p hp
    have hr : ContDiff ℝ ∞ rewardCoords := by unfold rewardCoords; fun_prop
    exact (hr.contDiffAt.comp p (forward_smooth P hP hp)).contDiffWithinAt
  · intro w hw
    have sumSmooth : ContDiff ℝ ∞ (residualSum P) := ContDiff.sum fun i _ => residual_smooth P i
    exact (((residual_smooth P 0).contDiffAt.div sumSmooth.contDiffAt (reverse_data hw).1).prodMk
      ((residual_smooth P 1).contDiffAt.div sumSmooth.contDiffAt (reverse_data hw).1)).contDiffWithinAt


noncomputable def weight (w : Point) (i : Items) := ((edgeScores w i)*(1-edgeScores w i))⁻¹

theorem weight_pos (w : Point) (i : Items) : 0 < weight w i := by
  fin_cases i <;> exact inv_pos.mpr (mul_pos (Real.sigmoid_pos _) (sub_pos.mpr (Real.sigmoid_lt_one _)))

noncomputable def scalar (P : Items → Items → ℝ) (hP : Admissible P) (p : Point) :=
  residualSum P (toReward P hP p)

theorem scalar_eq (P : Items → Items → ℝ) (hP : Admissible P) {p : Point} (hp : p ∈ triangle) (i : Items) :
    residual P (toReward P hP p) i = scalar P hP p*masses p i := by
  have he := (scalar_residual P hP (poolAt p) (fitted P hP p)
    (weighted_ranking P hP (poolAt p)).exists.choose_spec.2.2.1).1 i
  rw [poolAt_mass hp] at he
  exact sub_eq_iff_eq_add'.mpr he

theorem toReward_smooth (P : Items → Items → ℝ) (hP : Admissible P) {p : Point} (hp : p ∈ triangle) :
    ContDiffAt ℝ ∞ (toReward P hP) p := by
  have h : ContDiff ℝ ∞ rewardCoords := by unfold rewardCoords; fun_prop
  exact h.contDiffAt.comp p (forward_smooth P hP hp)

theorem scalar_smooth (P : Items → Items → ℝ) (hP : Admissible P) {p : Point} (hp : p ∈ triangle) :
    ContDiffAt ℝ ∞ (scalar P hP) p :=
  (show ContDiff ℝ ∞ (residualSum P) from ContDiff.sum fun i _ => residual_smooth P i).contDiffAt.comp p
    (toReward_smooth P hP hp)

theorem coordinate_differentials (P : Items → Items → ℝ) (hP : Admissible P) {p : Point}
    (hp : p ∈ triangle) (d : Point) :
    let w := toReward P hP p
    let dw := fderiv ℝ (toReward P hP) p d
    let k := scalar P hP p
    let dk := fderiv ℝ (scalar P hP) p d
    dw.2 = weight w 0*(p.1*dk+k*d.1) ∧
    dw.1 = -weight w 1*(p.2*dk+k*d.2) ∧
    dw.1-dw.2 = weight w 2*((1-p.1-p.2)*dk+k*(-d.1-d.2)) := by
  intro w dw k dk
  let path := fun t : ℝ => p+t • d
  have hd : HasDerivAt path d 0 := by simpa [path] using (((hasDerivAt_id (0:ℝ)).smul_const d).const_add p)
  have h0 : path 0=p := by simp [path]
  have comp (f : Point → Point) (hf : DifferentiableAt ℝ f p) :
      HasDerivAt (fun t => f (path t)) (fderiv ℝ f p d) 0 :=
    (show HasFDerivAt f _ (path 0) from h0 ▸ hf.hasFDerivAt).comp_hasDerivAt (0:ℝ) hd
  let W := fun t => toReward P hP (path t)
  let K := fun t => scalar P hP (path t)
  have dW : HasDerivAt W dw 0 := comp _ ((toReward_smooth P hP hp).differentiableAt (by simp))
  have dK : HasDerivAt K dk 0 :=
    (show HasFDerivAt (scalar P hP) (fderiv ℝ (scalar P hP) p) (path 0) from h0 ▸ ((scalar_smooth P hP hp).differentiableAt (by simp)).hasFDerivAt).comp_hasDerivAt (0:ℝ) hd
  have eqn i : (fun t => edgeScores (W t) i-cyclicProb P i) =ᶠ[𝓝 0] fun t => K t*masses (path t) i := by
    have e : Tendsto path (𝓝 0) (𝓝 p) := h0 ▸ hd.continuousAt
    filter_upwards [e (triangle_open.mem_nhds hp)] with t ht using scalar_eq P hP ht i
  let vel : Items → ℝ := ![d.1,d.2,-d.1-d.2]
  have md i : HasDerivAt (fun t => masses (path t) i) (vel i) 0 := by
    fin_cases i
    · exact hd.fst
    · exact hd.snd
    · convert (((hasDerivAt_const (0:ℝ) (1:ℝ)).sub hd.fst).sub hd.snd) using 1
      simp [vel]
  let slope := fun i => edgeScores w i*(1-edgeScores w i)
  let args : Items → ℝ := ![dw.2,-dw.1,dw.1-dw.2]
  have hu : HasDerivAt (fun t => (W t).1) dw.1 0 := dW.fst
  have hv : HasDerivAt (fun t => (W t).2) dw.2 0 := dW.snd
  have sd i : HasDerivAt (fun t => edgeScores (W t) i) (slope i*args i) 0 := by
    fin_cases i
    · simpa [slope,args,edgeScores,W,h0,w] using (Real.hasDerivAt_sigmoid _).comp (0:ℝ) hv
    · simpa [slope,args,edgeScores,W,h0,w] using (Real.hasDerivAt_sigmoid _).comp (0:ℝ) hu.neg
    · simpa [slope,args,edgeScores,W,h0,w] using (Real.hasDerivAt_sigmoid _).comp (0:ℝ) (hu.sub hv)
  have iden i : args i = weight w i*(masses p i*dk+k*vel i) := by
    have h := ((sd i).sub_const (cyclicProb P i)).unique ((dK.mul (md i)).congr_of_eventuallyEq (eqn i))
    have pos : slope i ≠ 0 := by have := weight_pos w i; exact (inv_pos.mp this).ne'
    dsimp only [weight]
    change args i = (slope i)⁻¹ * _
    rw [← div_eq_inv_mul,eq_div_iff pos]
    dsimp only [K] at h
    rw [h0] at h
    dsimp only [k]
    linarith only [h]
  exact ⟨iden 0,by have h := iden 1; change -dw.1 = weight w 1*(p.2*dk+k*d.2) at h; linarith,iden 2⟩

/-- The partial derivatives of the scalar and reward map, and the positive Jacobian
determinant. The two columns below are in the simplex coordinates (x,y). -/
theorem reward_jacobian (P : Items → Items → ℝ) (hP : Admissible P) {p : Point} (hp : p ∈ triangle) :
    let w := toReward P hP p
    let h := weight w
    let k := scalar P hP p
    let D := p.1*h 0+p.2*h 1+(1-p.1-p.2)*h 2
    let X := fderiv ℝ (toReward P hP) p (1,0)
    let Y := fderiv ℝ (toReward P hP) p (0,1)
    0 < D ∧
    fderiv ℝ (scalar P hP) p (1,0) = -k*(h 0-h 2)/D ∧
    fderiv ℝ (scalar P hP) p (0,1) = -k*(h 1-h 2)/D ∧
    X.1=k/D*h 1*p.2*(h 0-h 2) ∧ Y.1= -k/D*h 1*(h 2+p.1*(h 0-h 2)) ∧
    X.2=k/D*h 0*(h 2+p.2*(h 1-h 2)) ∧ Y.2= -k/D*h 0*p.1*(h 1-h 2) ∧
    X.1*Y.2-Y.1*X.2 = k^2*h 0*h 1*h 2/D ∧ (k ≠ 0 → 0 < X.1*Y.2-Y.1*X.2) := by
  intro w h k D X Y
  have hD : 0 < D := add_pos (add_pos (mul_pos hp.1 (weight_pos ..)) (mul_pos hp.2.1 (weight_pos ..)))
    (mul_pos hp.2.2 (weight_pos ..))
  let K := fderiv ℝ (scalar P hP) p
  have diff (d : Point) := coordinate_differentials P hP hp d
  have dk (d : Point) : K d = -k*((h 0-h 2)*d.1+(h 1-h 2)*d.2)/D := by
    obtain ⟨a,b,c⟩ := diff d
    apply (eq_div_iff hD.ne').mpr
    dsimp only [K,D,h,k,w] at *
    linear_combination -c+b-a
  have dx := dk (1,0)
  have dy := dk (0,1)
  simp only [mul_one,mul_zero,zero_add,add_zero] at dx dy
  obtain ⟨v₁,u₁,_⟩ := diff (1,0)
  obtain ⟨v₂,u₂,_⟩ := diff (0,1)
  change X.2=h 0*(p.1*K (1,0)+k*1) at v₁
  change X.1= -h 1*(p.2*K (1,0)+k*0) at u₁
  change Y.2=h 0*(p.1*K (0,1)+k*0) at v₂
  change Y.1= -h 1*(p.2*K (0,1)+k*1) at u₂
  rw [dx] at u₁ v₁
  rw [dy] at u₂ v₂
  have U : X.1=k/D*h 1*p.2*(h 0-h 2) := by rw [u₁]; ring
  have V : Y.1= -k/D*h 1*(h 2+p.1*(h 0-h 2)) := by
    rw [u₂]; field_simp [hD.ne']; dsimp [D]; ring
  have S : X.2=k/D*h 0*(h 2+p.2*(h 1-h 2)) := by
    rw [v₁]; field_simp [hD.ne']; dsimp [D]; ring
  have T : Y.2= -k/D*h 0*p.1*(h 1-h 2) := by rw [v₂]; ring
  have det : X.1*Y.2-Y.1*X.2 = k^2*h 0*h 1*h 2/D := by
    rw [U,V,S,T]; field_simp [hD.ne']; dsimp [D]; ring
  refine ⟨hD,dx,dy,U,V,S,T,det,fun hk => ?_⟩
  rw [det]
  exact div_pos (mul_pos (mul_pos (mul_pos (sq_pos_of_ne_zero hk) (weight_pos ..)) (weight_pos ..)) (weight_pos ..)) hD

end PreferenceLearning.Planar
