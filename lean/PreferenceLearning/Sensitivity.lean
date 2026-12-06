import PreferenceLearning.WeakPreferences

namespace PreferenceLearning
open Finset Set
variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def l1dist (p q : ι → ℝ) : ℝ := ∑ i, |p i-q i|

/-- Directional derivative of the actual finite Gibbs response in score coordinates. -/
theorem response_derivative (ρ : Pool ι) (τ : ℝ) (s d : ι → ℝ) (t : ℝ) (i : ι) :
    let b := response ρ τ (fun j => s j+t*d j)
    HasDerivAt (fun u => (response ρ τ (fun j => s j+u*d j)).mass i)
      (b.mass i*((d i - ∑ j, b.mass j*d j)/τ)) t := by
  intro b
  let w := fun (u : ℝ) j => Real.exp (Real.log (ρ.mass j)+(s j+u*d j)/τ)
  let Z := fun u => ∑ j, w u j
  have hz : 0 < Z t := sum_pos (fun j _ => Real.exp_pos _) univ_nonempty
  have hw (j) : HasDerivAt (fun u => w u j) (w t j*(d j/τ)) t := by
    simpa [w] using (((((hasDerivAt_id t).mul_const (d j)).const_add (s j)).div_const τ).const_add (Real.log (ρ.mass j))).exp
  have hd := (hw i).div (HasDerivAt.fun_sum (u := univ) (fun j _ => hw j)) hz.ne'
  convert hd using 1
  change w t i/Z t*((d i-∑ j, w t j/Z t*d j)/τ) =
    ((w t i*(d i/τ))*Z t - w t i*(∑ j, w t j*(d j/τ)))/(Z t)^2
  simp_rw [div_mul_eq_mul_div,mul_div_assoc',← sum_div]
  by_cases hτ : τ = 0
  · simp [hτ]
  · field_simp [hz.ne',hτ]

/-- The ℓ¹ response difference is bounded by the oscillation of the score difference
divided by the temperature. -/
theorem response_l1_bound (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) (r s : ι → ℝ) (D : ℝ)
    (hosc : ∀ i j, |(r i-s i)-(r j-s j)| ≤ D) :
    l1dist (response ρ τ r).mass (response ρ τ s).mass ≤ D/τ := by
  classical
  let d := fun i => r i-s i
  let b := fun t : ℝ => response ρ τ (fun i => s i+t*d i)
  have h0 : b 0 = response ρ τ s := by simp [b]
  have h1 : b 1 = response ρ τ r := by simp [b,d]
  let v := fun i => if (b 1).mass i < (b 0).mass i then (-1:ℝ) else 1
  let f := fun t => ∑ i, v i*(b t).mass i
  let rate := fun t i => (b t).mass i*((d i-∑ j, (b t).mass j*d j)/τ)
  have der t : HasDerivAt f (∑ i, v i*rate t i) t :=
    HasDerivAt.fun_sum fun i _ => (response_derivative ρ τ s d t i).const_mul _
  have mean t i : |d i-∑ j, (b t).mass j*d j| ≤ D := by
    have he : d i-∑ j, (b t).mass j*d j = ∑ j, (b t).mass j*(d i-d j) := by
      simp [mul_sub,sum_sub_distrib,← sum_mul,(b t).total]
    rw [he]
    apply (abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ j, (b t).mass j*D := sum_le_sum fun j _ => by
        rw [abs_mul,abs_of_pos ((b t).positive _)]
        exact mul_le_mul_of_nonneg_left (hosc i j) ((b t).positive j).le
      _ = D := by rw [← sum_mul,(b t).total,one_mul]
  have bound t : (∑ i, v i*rate t i) ≤ D/τ := calc
    _ ≤ ∑ i, |v i*rate t i| := sum_le_sum fun _ _ => le_abs_self _
    _ ≤ ∑ i, (b t).mass i*(D/τ) := sum_le_sum fun i _ => by
      have hv : |v i|=1 := by dsimp [v]; split_ifs <;> norm_num
      rw [abs_mul,hv,one_mul]
      dsimp only [rate]
      rw [abs_mul,abs_div,abs_of_pos ((b t).positive _),abs_of_pos hτ]
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (mean t i) hτ.le) ((b t).positive i).le
    _ = _ := by rw [← sum_mul,(b t).total,one_mul]
  obtain ⟨t,_,he⟩ := exists_hasDerivAt_eq_slope f _ (zero_lt_one' ℝ)
    (fun t _ => (der t).continuousAt.continuousWithinAt) (fun t _ => der t)
  simp only [sub_zero,div_one] at he
  have heq : f 1-f 0 = l1dist (b 1).mass (b 0).mass := by
    simp only [f,l1dist,← sum_sub_distrib,← mul_sub]
    apply sum_congr rfl
    intro i _
    by_cases h : (b 1).mass i < (b 0).mass i
    · simp [v,h,abs_of_neg (sub_neg.mpr h)]
    · simp [v,h,abs_of_nonneg (sub_nonneg.mpr (le_of_not_gt h))]
  rw [← h0,← h1,← heq,← he]
  exact bound t


/-- Comparing two exact fits by their largest and smallest score changes controls
their oscillation uniformly, even when sampling masses approach zero. -/
theorem fit_sensitivity {P : ι → ι → ℝ} {μ ν : Pool ι} {r s : ι → ℝ}
    (hr : IsFit P μ r) (hs : IsFit P ν s) {m R : ℝ} (hm : 0 < m)
    (hslope : ∀ i j, ∃ a ≥ m, link (r i-r j)-link (s i-s j) = a*((r i-r j)-(s i-s j)))
    (herr : ∀ i j, |P i j-link (s i-s j)| ≤ R) (u v : ι) :
    |(r u-s u)-(r v-s v)| ≤ 2*R/m*l1dist μ.mass ν.mass := by
  classical
  let d := fun i => r i-s i
  let avg := ∑ i, μ.mass i*d i
  let L := l1dist μ.mass ν.mass
  have row i : ∑ j, μ.mass j*(link (r i-r j)-link (s i-s j)) =
      ∑ j, (μ.mass j-ν.mass j)*(P i j-link (s i-s j)) := by
    simp only [mul_sub,sub_mul,sum_sub_distrib,hr i,hs i,win]
    ring
  have extreme (i : ι) (a : ℝ) (ha : |a|=1) (hmax : ∀ j, 0 ≤ a*(d i-d j)) :
      m*(a*(d i-avg)) ≤ R*L := by
    calc
      _ = ∑ j, μ.mass j*(m*(a*(d i-d j))) := by
        simp only [avg,mul_sub,sum_sub_distrib,mul_left_comm (μ.mass _) m,
          mul_left_comm (μ.mass _) a,← mul_sum,← sum_mul,μ.total,one_mul]
      _ ≤ ∑ j, μ.mass j*(a*(link (r i-r j)-link (s i-s j))) := by
        apply sum_le_sum
        intro j _
        obtain ⟨b,hb,he⟩ := hslope i j
        apply mul_le_mul_of_nonneg_left _ (μ.positive j).le
        rw [he]
        have h := mul_le_mul_of_nonneg_right hb (hmax j)
        dsimp only [d] at h ⊢
        linarith only [h]
      _ = a* ∑ j, (μ.mass j-ν.mass j)*(P i j-link (s i-s j)) := by
        rw [← row]; simp only [mul_sum,mul_left_comm]
      _ ≤ R*L := by
        apply (le_abs_self _).trans
        rw [abs_mul,ha,one_mul]
        apply (abs_sum_le_sum_abs _ _).trans
        dsimp only [L,l1dist]
        rw [mul_sum]
        apply sum_le_sum
        intro j _
        rw [abs_mul,mul_comm R]
        exact mul_le_mul_of_nonneg_left (herr i j) (abs_nonneg _)
  obtain ⟨i,_,hi⟩ := exists_max_image univ d univ_nonempty
  obtain ⟨j,_,hj⟩ := exists_min_image univ d univ_nonempty
  have upper := extreme i 1 (by norm_num) (fun k => by nlinarith [hi k (mem_univ k)])
  have lower := extreme j (-1) (by norm_num) (fun k => by nlinarith [hj k (mem_univ k)])
  have ub (k l : ι) : d k-d l ≤ 2*R/m*L := by
    rw [div_mul_eq_mul_div,le_div_iff₀ hm]
    nlinarith [mul_le_mul_of_nonneg_right (hi k (mem_univ k)) hm.le,
      mul_le_mul_of_nonneg_right (hj l (mem_univ l)) hm.le]
  exact abs_le.mpr ⟨by linarith [ub v u],ub u v⟩


/-- On each bounded score interval the link has a strictly positive minimum slope. -/
theorem link_slope_on {R : ℝ} (hR : 0 ≤ R) :
    ∃ m > 0, ∀ x ∈ Icc (-R) R, ∀ y ∈ Icc (-R) R, ∃ a ≥ m,
      link x-link y = a*(x-y) := by
  let g := fun t => 1-4*(link t-1/2)^2
  have cg : Continuous g := by
    have cl : Continuous link := continuous_iff_continuousAt.mpr fun t => (link_derivative t).continuousAt
    dsimp [g]; fun_prop
  obtain ⟨u,_,hu⟩ := (isCompact_Icc (a := -R) (b := R)).exists_isMinOn ⟨0,by constructor <;> linarith⟩ cg.continuousOn
  have pos : 0 < g u := by
    have h : 0 < Real.exp (-(4*u)) := Real.exp_pos _
    have hp : 0 < link u := by unfold link; positivity
    have hl : link u < 1 := by unfold link; apply (inv_lt_one₀ (by positivity)).mpr; linarith
    dsimp [g]; nlinarith [mul_pos hp (sub_pos.mpr hl)]
  have forward x y (hx : x ∈ Icc (-R) R) (hy : y ∈ Icc (-R) R) (h : x < y) :
      ∃ a ≥ g u, link y-link x = a*(y-x) := by
    obtain ⟨z,hz,he⟩ := exists_hasDerivAt_eq_slope link g h
      (fun t _ => (link_derivative t).continuousAt.continuousWithinAt) (fun t _ => link_derivative t)
    exact ⟨g z,hu ⟨hx.1.trans hz.1.le,hz.2.le.trans hy.2⟩,((eq_div_iff (sub_pos.mpr h).ne').mp he).symm⟩
  refine ⟨g u,pos,fun x hx y hy => ?_⟩
  rcases lt_trichotomy x y with h|rfl|h
  · obtain ⟨a,ha,he⟩ := forward x y hx hy h
    exact ⟨a,ha,by linarith⟩
  · exact ⟨g u,le_rfl,by simp⟩
  · exact forward y x hy hx h

/-- Strong regularization makes the DPO response contract uniformly over the entire
interior simplex, for every admissible preference matrix. -/
theorem dpo_high_temperature_lipschitz (P : ι → ι → ℝ) (hP : Admissible P) :
    ∃ K > 0, ∀ (ρ μ ν : Pool ι) (r s : ι → ℝ), IsFit P μ r → IsFit P ν s →
      ∀ τ > 0, l1dist (response ρ τ r).mass (response ρ τ s).mass ≤ K/τ*l1dist μ.mass ν.mass := by
  obtain ⟨R,hR,hrange⟩ := uniform_fit_range P hP
  obtain ⟨m,hm,hslope⟩ := link_slope_on hR
  refine ⟨2/m,by positivity,fun ρ μ ν r s hr hs τ hτ => ?_⟩
  have inside p z (hz : IsFit P p z) i j : z i-z j ∈ Icc (-R) R :=
    ⟨by linarith [hrange p z hz j i],hrange p z hz i j⟩
  have err i j : |P i j-link (s i-s j)| ≤ 1 := by
    have hp : 0 < link (s i-s j) := by unfold link; positivity
    have hl : link (s i-s j) < 1 := by unfold link; apply (inv_lt_one₀ (by positivity)).mpr; linarith [Real.exp_pos (-(4*(s i-s j)))]
    exact abs_le.mpr ⟨by linarith [hP.pos i j],by linarith [hP.lt_one i j]⟩
  have h := response_l1_bound ρ hτ r s _ (fit_sensitivity hr hs hm
    (fun i j => hslope _ (inside μ r hr i j) _ (inside ν s hs i j)) err)
  convert h using 1
  ring


private theorem link_deviation (x : ℝ) : |link x-1/2| ≤ |x| := by
  have pos (u : ℝ) (hu : 0 ≤ u) : |link u-1/2| ≤ u := by
    have hz : link 0 = 1/2 := by norm_num [link]
    have lo := link_strictMono.monotone hu
    rw [hz] at lo
    rw [abs_of_nonneg (sub_nonneg.mpr lo)]
    rcases hu.eq_or_lt with rfl|h
    · linarith
    obtain ⟨v,_,hv⟩ := exists_hasDerivAt_eq_slope link _ h
      (fun y _ => (link_derivative y).continuousAt.continuousWithinAt) (fun y _ => link_derivative y)
    rw [hz,sub_zero,eq_div_iff h.ne'] at hv
    nlinarith [mul_nonneg (sq_nonneg (link v-1/2)) hu]
  rcases le_total 0 x with h|h
  · simpa [abs_of_nonneg h] using pos x h
  · have he : link (-x)-1/2 = -(link x-1/2) := by rw [link_neg]; ring
    have hh := pos (-x) (neg_nonneg.mpr h)
    rwa [he,abs_neg,← abs_of_nonpos h] at hh

/-- For preferences within c/2 of a tie the DPO response is O(c/τ)-Lipschitz,
uniformly over the reference and every pair of interior pools. -/
theorem dpo_weak_lipschitz :
    ∃ K > 0, ∀ (P : ι → ι → ℝ), Admissible P → ∀ c ∈ Icc (0:ℝ) (1/2),
      (∀ i j, |P i j-1/2| ≤ c/2) → ∀ (ρ μ ν : Pool ι) (r s : ι → ℝ),
      IsFit P μ r → IsFit P ν s → ∀ τ > 0,
      l1dist (response ρ τ r).mass (response ρ τ s).mass ≤ K*c/τ*l1dist μ.mass ν.mass := by
  let n : ℝ := Fintype.card ι
  have hn : 0 < n := Nat.cast_pos.mpr Fintype.card_pos
  obtain ⟨m,hm,hslope⟩ := link_slope_on hn.le
  refine ⟨2*(n+1)/m,by positivity,fun P hP c hc hclose ρ μ ν r s hr hs τ hτ => ?_⟩
  have hb (p : Pool ι) (z : ι → ℝ) (hz : IsFit P p z) i j : |z i-z j| ≤ n*c :=
    weak_fit_range hc.1 hc.2 hP (fun i j => by linarith [(abs_le.mp (hclose i j)).1]) hz i j
  have inside p z (hz : IsFit P p z) i j : z i-z j ∈ Icc (-n) n := by
    have := abs_le.mp ((hb p z hz i j).trans (show n*c ≤ n by nlinarith [mul_le_mul_of_nonneg_left hc.2 hn.le]))
    exact this
  have err i j : |P i j-link (s i-s j)| ≤ (n+1)*c := by
    calc
      _ = |(P i j-1/2)-(link (s i-s j)-1/2)| := by ring_nf
      _ ≤ _ := (abs_sub ..).trans (add_le_add (hclose i j) ((link_deviation _).trans (hb ν s hs i j)))
      _ ≤ _ := by linarith [hc.1]
  have h := response_l1_bound ρ hτ r s _ (fit_sensitivity hr hs hm
    (fun i j => hslope _ (inside μ r hr i j) _ (inside ν s hs i j)) err)
  convert h using 1
  ring

end PreferenceLearning
