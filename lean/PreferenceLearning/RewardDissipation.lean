import PreferenceLearning.FitCalculus

namespace PreferenceLearning
open Finset Set
variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
theorem reward_gradient_sum (P : ι → ι → ℝ) (hP : Admissible P) (μ : Pool ι) (r : ι → ℝ) :
    ∑ i,rewardGradient P μ r i=0 := by
  let T := fun i j => link (r i-r j)-P i j
  have sk i j : T j i = -T i j := by
    dsimp [T]; rw [show r j-r i= -(r i-r j) by ring,link_neg]; linarith [hP.reciprocal i j]
  have eqn i : rewardGradient P μ r i=4*(μ.mass i*action T μ.mass i) := by
    simp only [rewardGradient,T,action,mul_comm (μ.mass _) (link _-_ ),mul_assoc]
  simp only [eqn,← mul_sum,skew_quadratic T sk,mul_zero]

omit [Nonempty ι] in
theorem reward_gradient_pairing (P : ι → ι → ℝ) (μ : Pool ι) (s r : ι → ℝ)
    (hs : IsFit P μ s) :
    let d := r-s
    ∑ i,d i*rewardGradient P μ r i =
      2*∑ i,∑ j, μ.mass i*μ.mass j*(d i-d j)*(link (r i-r j)-link (s i-s j)) := by
  intro d
  let w := fun i j => μ.mass i*μ.mass j*(link (r i-r j)-link (s i-s j))
  have sk i j : w j i= -w i j := by
    dsimp [w]; rw [show r j-r i= -(r i-r j) by ring,show s j-s i= -(s i-s j) by ring,link_neg,link_neg]; ring
  have row i : rewardGradient P μ r i=4*∑ j,w i j := by
    have zero := (gradient_zero_iff.mpr hs) i
    calc
      _ = rewardGradient P μ r i-rewardGradient P μ s i := by rw [zero,sub_zero]
      _ = _ := by
        simp only [rewardGradient,w,mul_sub,sum_sub_distrib,← mul_sum,mul_assoc]; ring
  have flip : (∑ i,∑ j, d j*w i j) = -(∑ i,∑ j,d i*w i j) := by
    rw [sum_comm]
    simp only [← sum_neg_distrib]
    apply sum_congr rfl; intro i _; apply sum_congr rfl; intro j _; rw [sk j i]; ring
  have fac i j : μ.mass i*μ.mass j*(d i-d j)*(link (r i-r j)-link (s i-s j)) =
      d i*w i j-d j*w i j := by dsimp [w]; ring
  simp only [fac,sum_sub_distrib,flip,row,mul_left_comm (d _) (4:ℝ),mul_sum]
  simp only [← mul_sum]
  ring

omit [Nonempty ι] in
theorem reward_dissipative (P : ι → ι → ℝ) (μ : Pool ι) (s r : ι → ℝ) (hs : IsFit P μ s) :
    0 ≤ ∑ i,(r i-s i)*rewardGradient P μ r i := by
  rw [show (∑ i,(r i-s i)*rewardGradient P μ r i)=_ from reward_gradient_pairing P μ s r hs]
  refine mul_nonneg (by norm_num) (sum_nonneg fun i _ => sum_nonneg fun j _ => ?_)
  change 0 ≤ μ.mass i*μ.mass j*(r i-s i-(r j-s j))*(link (r i-r j)-link (s i-s j))
  rw [show r i-s i-(r j-s j)=(r i-r j)-(s i-s j) by ring,mul_assoc]
  rcases le_total (r i-r j) (s i-s j) with h|h
  · exact mul_nonneg (mul_pos (μ.positive _) (μ.positive _)).le
      (mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h) (sub_nonpos.mpr (link_strictMono.monotone h)))
  · exact mul_nonneg (mul_pos (μ.positive _) (μ.positive _)).le
      (mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (link_strictMono.monotone h)))

/-- Uniform curvature on a bounded reward set and a compact interior pool set. -/
theorem reward_coercive_uniform (P : ι → ι → ℝ) {R b : ℝ} (hR : 0 ≤ R) (hb : 0 < b) :
    ∃ k > 0, ∀ (s : ι → ℝ), (∀ i j, |s i-s j| ≤ R) → ∀ (μ : Pool ι) (r : ι → ℝ),
      IsFit P μ s → (∀ i,b ≤ μ.mass i) → (∀ i j, |r i-r j| ≤ R) → (∑ i,(r i-s i))=0 →
      k*(∑ i,(r i-s i)^2) ≤ ∑ i,(r i-s i)*rewardGradient P μ r i := by
  obtain ⟨m,hm,sl⟩ := link_slope_on hR
  let n : ℝ := Fintype.card ι
  refine ⟨4*b*b*m*n,by dsimp [n]; positivity,fun s hsR μ r fit hμ hr hc => ?_⟩
  let d := r-s
  have row i j : b*b*m*(d i-d j)^2 ≤ μ.mass i*μ.mass j*(d i-d j)*(link (r i-r j)-link (s i-s j)) := by
    obtain ⟨a,ha,eq⟩ := sl (r i-r j) (abs_le.mp (hr i j)) (s i-s j) (abs_le.mp (hsR i j))
    rw [show (r i-r j)-(s i-s j)=d i-d j by dsimp [d]; ring] at eq
    rw [eq]
    have le := mul_le_mul (mul_le_mul (hμ i) (hμ j) hb.le (μ.positive _).le) ha hm.le
      (mul_pos (μ.positive _) (μ.positive _)).le
    nlinarith only [mul_le_mul_of_nonneg_right le (sq_nonneg (d i-d j))]
  have var : (∑ i,∑ j,(d i-d j)^2) = 2*n*∑ i,(d i)^2 := by
    have cent : ∑ i,d i=0 := hc
    simp only [sub_sq,sum_add_distrib,sum_sub_distrib,← mul_sum,cent,mul_zero,sub_zero,
      sum_const,card_univ,nsmul_eq_mul]
    dsimp only [n]
    ring
  calc _ = 2*∑ i,∑ j,b*b*m*(d i-d j)^2 := by simp only [← mul_sum,var]; dsimp only [d,Pi.sub_apply]; ring
       _ ≤ _ := (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => sum_le_sum fun j _ => row i j) (by norm_num : (0:ℝ) ≤ 2)).trans_eq (reward_gradient_pairing P μ s r fit).symm

/-- Specialization to a fixed reward target. -/
theorem reward_coercive (P : ι → ι → ℝ) (s : ι → ℝ) {R b : ℝ} (hR : 0 ≤ R) (hb : 0 < b)
    (hsR : ∀ i j, |s i-s j| ≤ R) :
    ∃ k > 0, ∀ (μ : Pool ι) (r : ι → ℝ), IsFit P μ s → (∀ i,b ≤ μ.mass i) →
      (∀ i j, |r i-r j| ≤ R) → (∑ i,(r i-s i))=0 →
      k*(∑ i,(r i-s i)^2) ≤ ∑ i,(r i-s i)*rewardGradient P μ r i := by
  obtain ⟨k,hk,coercive⟩ := reward_coercive_uniform P hR hb
  exact ⟨k,hk,coercive s hsR⟩

end PreferenceLearning
