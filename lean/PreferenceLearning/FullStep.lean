import PreferenceLearning.Sensitivity

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def dpoResponse (P : ι → ι → ℝ) (hP : Admissible P) (ρ : Pool ι)
    (τ : ℝ) (μ : Pool ι) : Pool ι :=
  response ρ τ (weighted_ranking P hP μ).exists.choose

theorem dpo_response_eq_fit {P : ι → ι → ℝ} (hP : Admissible P) (ρ μ : Pool ι) (τ : ℝ)
    {r : ι → ℝ} (hr : IsFit P μ r) : dpoResponse P hP ρ τ μ = response ρ τ r := by
  let s := (weighted_ranking P hP μ).exists.choose
  have hs : IsFit P μ s := (weighted_ranking P hP μ).exists.choose_spec.2.2.1
  obtain ⟨c,hc⟩ := fit_unique_mod_constant hs hr
  have logits i : Real.log (ρ.mass i)+s i/τ = Real.log (ρ.mass i)+r i/τ+c/τ := by rw [hc]; ring
  apply Pool.ext
  funext i
  change Real.exp (Real.log (ρ.mass i)+s i/τ)/(∑ j, Real.exp (Real.log (ρ.mass j)+s j/τ)) = _
  simp only [logits,Real.exp_add,← sum_mul]
  rw [mul_div_mul_right _ _ (Real.exp_ne_zero _)]
  simp [response,softmax,Real.exp_add]

omit [Nonempty ι] in
private theorem l1_mix (p q ν : Pool ι) (ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) :
    l1dist (mix p ν ε h₀ h₁).mass (mix q ν ε h₀ h₁).mass = (1-ε)*l1dist p.mass q.mass := by
  simp only [l1dist,mix,add_sub_add_right_eq_sub,← mul_sub,abs_mul,
    abs_of_nonneg (sub_nonneg.mpr h₁),mul_sum]

def GeometricConvergence (F : Pool ι → Pool ι) (k : ℝ) : Prop :=
  ∃ z : Pool ι, F z = z ∧ (∀ y, F y = y → y = z) ∧ ∀ p : Pool ι,
    (∀ n : ℕ, l1dist ((F^[n] p).mass) z.mass ≤ k^n*l1dist p.mass z.mass) ∧
    Tendsto (fun n : ℕ => (F^[n] p).mass) atTop (𝓝 z.mass)

omit [Nonempty ι] in
/-- Global geometric convergence of full steps under mixed sampling, with the
factor (1−ε)L. The existence premise is supplied for both learning rules below. -/
theorem mixed_full_step (Q : Pool ι → Pool ι) (ν : Pool ι) {ε L : ℝ}
    (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) (hL : 0 ≤ L)
    (hlip : ∀ p q, l1dist (Q p).mass (Q q).mass ≤ L*l1dist p.mass q.mass)
    (hc : (1-ε)*L < 1) (hex : ∃ p : Pool ι, Q (mix p ν ε h₀ h₁) = p) :
    let F := fun p => Q (mix p ν ε h₀ h₁)
    GeometricConvergence F ((1-ε)*L) := by
  intro F
  let k := (1-ε)*L
  have hk : 0 ≤ k := mul_nonneg (sub_nonneg.mpr h₁) hL
  have hl p q : l1dist (F p).mass (F q).mass ≤ k*l1dist p.mass q.mass := by
    have h := hlip (mix p ν ε h₀ h₁) (mix q ν ε h₀ h₁)
    rwa [l1_mix,mul_left_comm L,← mul_assoc] at h
  obtain ⟨z,hz⟩ := hex
  change F z = z at hz
  have rate (p : Pool ι) (n : ℕ) : l1dist ((F^[n] p).mass) z.mass ≤ k^n*l1dist p.mass z.mass := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Function.iterate_succ_apply',pow_succ']
      have hh := hl (F^[n] p) z
      rw [hz] at hh
      simpa only [mul_assoc] using hh.trans (mul_le_mul_of_nonneg_left ih hk)
  have lim (p : Pool ι) : Tendsto (fun n : ℕ => (F^[n] p).mass) atTop (𝓝 z.mass) := by
    apply tendsto_pi_nhds.mpr
    intro i
    apply tendsto_iff_dist_tendsto_zero.mpr
    have hb := (tendsto_pow_atTop_nhds_zero_of_lt_one hk hc).mul_const (l1dist p.mass z.mass)
    apply squeeze_zero (fun _ => dist_nonneg) _ (by simpa using hb)
    intro n
    rw [Real.dist_eq]
    apply le_trans _ (rate p n)
    exact single_le_sum (fun j _ => abs_nonneg ((F^[n] p).mass j-z.mass j)) (mem_univ i)
  refine ⟨z,hz,fun y hy => ?_,fun p => ⟨rate p,lim p⟩⟩
  have hyf : ∀ n : ℕ, F^[n] y = y := fun n => Function.IsFixedPt.iterate hy n
  exact Pool.ext (tendsto_nhds_unique tendsto_const_nhds (by simpa only [hyf] using lim y))

/-- The contraction criterion for either algorithm, with existence discharged for
each full-step rule at the requested baseline share. -/
theorem full_step_contraction (P : ι → ι → ℝ) (hP : Admissible P) (ρ ν : Pool ι)
    {τ ε L : ℝ} (hτ : 0 < τ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1) (hL : 0 ≤ L)
    (Q : Pool ι → Pool ι)
    (hQ : Q = (fun μ => response ρ τ (action (fun i j => P i j-1/2) μ.mass)) ∨
      Q = dpoResponse P hP ρ τ)
    (hlip : ∀ p q, l1dist (Q p).mass (Q q).mass ≤ L*l1dist p.mass q.mass)
    (hc : (1-ε)*L < 1) :
    GeometricConvergence (fun p => Q (mix p ν ε h₀ h₁)) ((1-ε)*L) := by
  apply mixed_full_step Q ν h₀ h₁ hL hlip hc
  rcases hQ with rfl|rfl
  · let A := fun i j => P i j-1/2
    have sk i j : A j i = -A i j := by dsimp [A]; linarith [hP.reciprocal i j]
    obtain ⟨p,hp,_⟩ := ipo_fixed_point ρ ν hτ ε A sk
    exact ⟨p,Pool.ext hp⟩
  · obtain ⟨p,r,hr,hp⟩ := dpo_fixed_exists P hP ρ ν τ ε h₀ h₁
    exact ⟨p,(dpo_response_eq_fit hP ρ _ τ hr).trans (Pool.ext hp)⟩

theorem ipo_lipschitz (A : ι → ι → ℝ) {c : ℝ} (hA : ∀ i j, |A i j| ≤ c/2)
    (ρ μ ν : Pool ι) {τ : ℝ} (hτ : 0 < τ) :
    l1dist (response ρ τ (action A μ.mass)).mass (response ρ τ (action A ν.mass)).mass ≤
      c/τ*l1dist μ.mass ν.mass := by
  have bound i : |action A μ.mass i-action A ν.mass i| ≤ c/2*l1dist μ.mass ν.mass := by
    simp only [action,← sum_sub_distrib,← mul_sub]
    apply (abs_sum_le_sum_abs _ _).trans
    simp only [l1dist,mul_sum]
    exact sum_le_sum fun j _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hA i j) (abs_nonneg _)
  have h := response_l1_bound ρ hτ (action A μ.mass) (action A ν.mass) (c*l1dist μ.mass ν.mass)
    (fun i j => (abs_sub ..).trans (by linarith [bound i,bound j]))
  convert h using 1
  ring


/-- A single positive smallness threshold works for both population updates, every
baseline share, and every full-support reference and baseline. -/
theorem weak_full_step {τ : ℝ} (hτ : 0 < τ) :
    ∃ δ > 0, ∀ (P : ι → ι → ℝ) (hP : Admissible P),
      (∀ i j, |P i j-1/2| ≤ δ/2) → ∀ (ρ ν : Pool ι) (ε : ℝ) (h₀ : 0 ≤ ε) (h₁ : ε ≤ 1),
      let A := fun i j => P i j-1/2
      (∃ k ∈ Ico (0:ℝ) 1, GeometricConvergence (fun p => response ρ τ (ipoScore A ε ν p.mass)) k) ∧
      ∃ k ∈ Ico (0:ℝ) 1, GeometricConvergence (fun p => dpoResponse P hP ρ τ (mix p ν ε h₀ h₁)) k := by
  obtain ⟨K,hK,hLip⟩ := dpo_weak_lipschitz (ι := ι)
  let δ := min (1/2:ℝ) (τ/(2*(K+1)))
  have hδ : 0 < δ := lt_min (by norm_num) (by positivity)
  have small : (K+1)*δ ≤ τ/2 := by
    have h := (le_div_iff₀ (by positivity : 0 < 2*(K+1))).mp (min_le_right (1/2:ℝ) (τ/(2*(K+1))))
    change (K+1)*min _ _ ≤ _
    linarith
  have c1 : δ/τ < 1 := (div_lt_one hτ).mpr (by nlinarith [mul_nonneg hK.le hδ.le])
  have c2 : K*δ/τ < 1 := (div_lt_one hτ).mpr (by linarith)
  refine ⟨δ,hδ,fun P hP hc ρ ν ε h₀ h₁ => ?_⟩
  intro A
  have sk i j : A j i = -A i j := by dsimp [A]; linarith [hP.reciprocal i j]
  have shrink {L : ℝ} (hl : 0 ≤ L) (hh : L < 1) : (1-ε)*L ∈ Ico (0:ℝ) 1 :=
    ⟨mul_nonneg (sub_nonneg.mpr h₁) hl,(mul_le_of_le_one_left hl (by linarith)).trans_lt hh⟩
  constructor
  · have hm := shrink (div_nonneg hδ.le hτ.le) c1
    refine ⟨_,hm,?_⟩
    obtain ⟨p,hp,_⟩ := ipo_fixed_point ρ ν hτ ε A sk
    exact mixed_full_step (fun μ => response ρ τ (action A μ.mass)) ν h₀ h₁ (div_nonneg hδ.le hτ.le)
      (fun μ ν => ipo_lipschitz A hc ρ μ ν hτ) hm.2 ⟨p,Pool.ext hp⟩
  · have hL : 0 ≤ K*δ/τ := by positivity
    have hm := shrink hL c2
    obtain ⟨p,r,hr,hp⟩ := dpo_fixed_exists P hP ρ ν τ ε h₀ h₁
    refine ⟨_,hm,mixed_full_step _ ν h₀ h₁ hL ?_ hm.2 ⟨p,?_⟩⟩
    · intro μ v
      exact hLip P hP δ ⟨hδ.le,min_le_left ..⟩ hc ρ μ v _ _
        (weighted_ranking P hP μ).exists.choose_spec.2.2.1
        (weighted_ranking P hP v).exists.choose_spec.2.2.1 τ hτ
    · rw [dpo_response_eq_fit hP ρ _ τ hr]
      exact Pool.ext hp

end PreferenceLearning
