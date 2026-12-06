import PreferenceLearning.Gap

namespace PreferenceLearning
open Finset Filter
open scoped Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def partition (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) :=
  ∑ j, Real.exp (Real.log (ρ.mass j)+s j/τ)

private theorem partition_pos (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) : 0 < partition ρ τ s :=
  sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty

private theorem log_response_exact (ρ : Pool ι) (τ : ℝ) (s : ι → ℝ) (i) :
    Real.log ((response ρ τ s).mass i) = Real.log (ρ.mass i)+s i/τ-Real.log (partition ρ τ s) := by
  change Real.log (Real.exp (Real.log (ρ.mass i)+s i/τ)/partition ρ τ s) = _
  rw [Real.log_div (Real.exp_pos _).ne' (partition_pos _ _ _).ne',Real.log_exp]

/-- The regularized gap in closed form for a skew-symmetric preference game. -/
noncomputable def gap (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) (p : ι → ℝ) :=
  τ*(Real.log (partition ρ τ (action A p))+kl p ρ)

theorem gap_eq_kl (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j) (ρ : Pool ι)
    {τ : ℝ} (hτ : 0 < τ) {p : ι → ℝ} (hp : p ∈ stdSimplex ℝ ι) :
    gap A ρ τ p = τ*kl p (response ρ τ (action A p)) := by
  have he (i) : τ*(p i*(Real.log (p i)-Real.log ((response ρ τ (action A p)).mass i))) =
      τ*(p i*(Real.log (p i)-Real.log (ρ.mass i))) - p i * action A p i +
      (τ*Real.log (partition ρ τ (action A p))) * p i := by
    rw [log_response_exact]
    field_simp
    ring
  have hh := sum_congr (s₁ := univ) rfl (fun i _ => he i)
  simp only [sum_add_distrib,sum_sub_distrib,← mul_sum,hp.2,mul_one,skew_quadratic A hA,sub_zero] at hh
  unfold gap kl
  linarith

private theorem continuous_gap (A : ι → ι → ℝ) (ρ : Pool ι) (τ : ℝ) : Continuous (gap A ρ τ) := by
  unfold gap
  apply Continuous.const_mul
  apply Continuous.add
  · apply Continuous.log _ (fun p => (partition_pos ρ τ (action A p)).ne')
    unfold partition action
    fun_prop
  · unfold kl
    simp only [mul_sub]
    exact continuous_finset_sum _ fun i _ => (Real.continuous_mul_log.comp (continuous_apply i)).sub
      ((continuous_apply i).mul continuous_const)

/-- Derivative of the physical-time gap from the actual pool equation, at any t ≥ 0. -/
theorem history_gap_deriv (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j)
    (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) (p : ℝ → Pool ι) (t : ℝ) (ht : 0 ≤ t)
    (hp : ∀ i, HasDerivAt (fun u => (p u).mass i)
      (((response ρ τ (action A (p t).mass)).mass i - (p t).mass i)/(1+t)) t) :
    HasDerivAt (fun u => (1+u)*gap A ρ τ (p u).mass)
      (-τ * kl (response ρ τ (action A (p t).mass)).mass (p t)) t := by
  let m := (p t).mass
  let s := action A m
  let b := response ρ τ s
  let v := fun i => (b.mass i-m i)/(1+t)
  let w := fun u => action A (p u).mass
  let Z := partition ρ τ s
  have hZ := partition_pos ρ τ s
  have hclock : 0 < 1+t := by linarith
  have hs (i) : HasDerivAt (fun u => w u i) (action A v i) t :=
    HasDerivAt.fun_sum fun j _ => (hp j).const_mul _
  have hz : HasDerivAt (fun u => partition ρ τ (w u))
      (∑ i, Real.exp (Real.log (ρ.mass i)+s i/τ)*(action A v i/τ)) t := by
    apply HasDerivAt.fun_sum
    exact fun i _ => (((hs i).div_const τ).const_add (Real.log (ρ.mass i))).exp
  have hlog : HasDerivAt (fun u => Real.log (partition ρ τ (w u))) ((∑ i, b.mass i * action A v i)/τ) t := by
    convert hz.log hZ.ne' using 1
    simp only [sum_div]
    apply sum_congr rfl
    intro i _
    change (_ / Z * _) / τ = (_ * (_/τ))/Z
    ring
  have hk (i) : HasDerivAt (fun u => (p u).mass i * (Real.log ((p u).mass i)-Real.log (ρ.mass i)))
      (v i*(Real.log (m i)-Real.log (ρ.mass i)+1)) t := by
    convert (hp i).mul (((hp i).log ((p t).positive i).ne').sub_const (Real.log (ρ.mass i))) using 1
    change v i*(Real.log (m i)-Real.log (ρ.mass i)+1) = v i*(Real.log (m i)-Real.log (ρ.mass i))+m i*(v i/m i)
    field_simp [show m i ≠ 0 from ((p t).positive i).ne']
  have he := ((hlog.add (HasDerivAt.fun_sum (u := univ) (fun i _ => hk i))).const_mul τ)
  have hall := ((hasDerivAt_id t).const_add 1).mul he
  convert hall using 1
  change -τ*kl b.mass (p t) = 1 * _ + (1+t)*(τ*(_+_))
  have split (i) : (1+t)*action A v i = action A b.mass i - s i := by
    simp only [v,action,s,mul_sum,← sum_sub_distrib]
    apply sum_congr rfl
    intro j _
    field_simp
  have hb (i) : τ*(Real.log (b.mass i)-Real.log (ρ.mass i)) = s i-τ*Real.log Z := by
    rw [show Real.log (b.mass i) = _ from log_response_exact ρ τ s i]
    dsimp [Z]
    field_simp
    ring
  have hmain (i) :
      (1+t) * (b.mass i*action A v i) + τ*((1+t)*(v i*(Real.log (m i)-Real.log (ρ.mass i)+1))) +
        τ*(m i*(Real.log (m i)-Real.log (ρ.mass i))) =
      b.mass i*action A b.mass i - τ*(b.mass i*(Real.log (b.mass i)-Real.log (m i))) -
        (τ*Real.log Z)*b.mass i + τ*(b.mass i-m i) := by
    have hvel : (1+t)*v i = b.mass i - m i := by dsimp [v]; field_simp
    linear_combination b.mass i * split i + τ*(Real.log (m i)-Real.log (ρ.mass i)+1)*hvel + b.mass i * hb i
  have hsum := sum_congr (s₁ := univ) rfl (fun i _ => hmain i)
  simp only [sum_add_distrib,sum_sub_distrib,← mul_sum,b.total,skew_quadratic A hA,
    show ∑ i, m i = 1 from (p t).total,mul_one,sub_self,mul_zero,add_zero] at hsum
  change -τ*kl b.mass (p t) = 1*(τ*(Real.log Z+kl m ρ))+
    (1+t)*(τ*((∑ i,b.mass i*action A v i)/τ+∑ i,v i*(Real.log (m i)-Real.log (ρ.mass i)+1)))
  unfold kl
  field_simp
  linarith

/-- Gap decay and convergence of both the pool and the instantaneous IPO response for
every full-support trajectory satisfying the history ODE on nonnegative physical time. -/
theorem ipo_history_convergence (A : ι → ι → ℝ) (hA : ∀ i j, A j i = -A i j)
    (ρ : Pool ι) {τ : ℝ} (hτ : 0 < τ) (p : ℝ → Pool ι)
    (hp : ∀ t ≥ 0, ∀ i, HasDerivAt (fun u => (p u).mass i)
      (((response ρ τ (action A (p t).mass)).mass i - (p t).mass i)/(1+t)) t) :
    (∀ t ≥ 0, gap A ρ τ (p t).mass ≤ gap A ρ τ (p 0).mass / (1+t)) ∧
    ∃ q : Pool ι, (∀ v ∈ stdSimplex ℝ ι, gain A ρ τ q.mass v ≤ 0) ∧
      Tendsto (fun t => (p t).mass) atTop (𝓝 q.mass) ∧
      Tendsto (fun t => (response ρ τ (action A (p t).mass)).mass) atTop (𝓝 q.mass) := by
  let G := fun t => gap A ρ τ (p t).mass
  let V := fun t => (1+t)*G t
  let b := fun t => response ρ τ (action A (p t).mass)
  have simple (q : Pool ι) : q.mass ∈ stdSimplex ℝ ι := ⟨fun i => (q.positive i).le,q.total⟩
  have hV (t) (ht : 0 ≤ t) : HasDerivAt V (-τ*kl (b t).mass (p t)) t :=
    history_gap_deriv A hA ρ hτ p t ht (hp t ht)
  have ant : AntitoneOn V (Set.Ici 0) := by
    apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
      (fun t ht => (hV t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hV t (interior_subset ht)).hasDerivWithinAt)
    intro t _
    exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hτ.le)
      (kl_nonneg_eq (simple (b t)) (p t)).1
  have rate (t) (ht : 0 ≤ t) : G t ≤ G 0/(1+t) := by
    apply (le_div_iff₀ (by linarith)).mpr
    simpa [V,mul_comm] using ant Set.self_mem_Ici ht ht
  have hn (t) : 0 ≤ G t := by
    dsimp [G]
    rw [gap_eq_kl A hA ρ hτ (simple (p t))]
    exact mul_nonneg hτ.le (kl_nonneg_eq (simple (p t)) (b t)).1
  have gzero : Tendsto G atTop (𝓝 0) := by
    have hi : Tendsto (fun t : ℝ => 1+t) atTop atTop := tendsto_atTop_add_const_left atTop 1 tendsto_id
    have hh := (tendsto_inv_atTop_zero.comp hi).const_mul (G 0)
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
      (by simpa [div_eq_mul_inv,Function.comp_def] using hh)
      (.of_forall hn)
    filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht using rate t ht
  obtain ⟨q,hq,hu⟩ := ipo_fixed_point ρ ρ hτ 0 A hA
  have hfix : (response ρ τ (action A q.mass)).mass = q.mass := by simpa [ipoScore] using hq
  have lim : Tendsto (fun t => (p t).mass) atTop (𝓝 q.mass) := by
    apply (isCompact_stdSimplex ℝ ι).tendsto_nhds_of_unique_mapClusterPt (.of_forall (fun t => simple (p t)))
    intro x hx hc
    obtain ⟨seq,hs,ht⟩ := hc.exists_seq_tendsto
    have he : gap A ρ τ x = 0 := tendsto_nhds_unique (((continuous_gap A ρ τ).tendsto x).comp hs)
      (gzero.comp ht)
    rw [gap_eq_kl A hA ρ hτ hx] at he
    let z := response ρ τ (action A x)
    have hzx : z.mass = x := ((kl_nonneg_eq hx z).2.mp ((mul_eq_zero.mp he).resolve_left hτ.ne')).symm
    have hz : (response ρ τ (ipoScore A 0 ρ z.mass)).mass = z.mass := by
      simp only [ipoScore,sub_zero,one_mul,zero_mul,add_zero]
      rw [hzx]
      exact hzx
    exact hzx.symm.trans (congrArg Pool.mass (hu z hz))
  refine ⟨rate,q,(nash_iff_response A hA ρ hτ (simple q)).2 hfix.symm,lim,?_⟩
  have cb : Continuous (fun v : ι → ℝ => (response ρ τ (action A v)).mass) := by
    unfold response softmax action
    fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  simpa only [Function.comp_def,hfix] using (cb.tendsto q.mass).comp lim

end PreferenceLearning
