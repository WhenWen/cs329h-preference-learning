import PreferenceLearning.RewardConvergence

namespace PreferenceLearning
open Finset Set Filter
open scoped Topology
variable {ι : Type*} [Fintype ι] [Nonempty ι]

private def rewardOffset (c : ℝ) (w : RewardState ι) : RewardState ι :=
  w+((fun _ => c),0)

private theorem rlhf_field_offset (P : ι → ι → ℝ) (ρ : Pool ι) (τ α : ℝ)
    (sample : (ι → ℝ) → Pool ι) (c : ℝ) (w : RewardState ι) :
    rlhfField P ρ τ α sample (rewardOffset c w)=rlhfField P ρ τ α sample w := by
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have eq i : Real.log (ρ.mass i)+(w.1 i+c)/τ=(Real.log (ρ.mass i)+w.1 i/τ)+c/τ := by ring
  apply Prod.ext
  · ext i
    simp [rlhfField,rewardGradient,rewardOffset]
  · ext i
    simp only [rlhfField,rewardOffset,Prod.fst_add,Prod.snd_add,add_zero,targetLogits,center,Pi.add_apply,
      Pi.sub_apply,eq,sum_add_distrib,sum_const,card_univ,nsmul_eq_mul]
    field_simp; ring

/-- Remove the centering convention for a joint global convergence result.
A constant reward shift is conserved and does not affect the limiting policy. -/
theorem rlhf_remove_centering {P : ι → ι → ℝ} {ρ : Pool ι} {τ α : ℝ}
    {sample : (ι → ℝ) → Pool ι} {s : ι → ℝ} (global : RlhfGlobalAt P ρ τ α sample s)
    (w₀ : RewardState ι) :
    let c := (∑ i,w₀.1 i)/(Fintype.card ι : ℝ)
    (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (rlhfField P ρ τ α sample (w t)) t) ∧
    ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (rlhfField P ρ τ α sample (w t)) t) →
      Tendsto w atTop (𝓝 ((fun i => s i+c),targetLogits ρ τ s)) ∧
      Tendsto (fun t => (softmax (w t).2).mass) atTop (𝓝 (softmax (targetLogits ρ τ s)).mass) := by
  intro c
  let u₀ := rewardOffset (-c) w₀
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have cent : ∑ i,u₀.1 i=0 := by
    simp only [u₀,rewardOffset,Prod.fst_add,Pi.add_apply,sum_add_distrib,sum_const,card_univ,nsmul_eq_mul,c]
    field_simp; ring
  have recover (w : RewardState ι) : rewardOffset c (rewardOffset (-c) w)=w := by
    apply Prod.ext <;> ext i <;> simp [rewardOffset,add_assoc]
  have shift (u : ℝ → RewardState ι) (a : ℝ)
      (hd : ∀ t, HasDerivAt u (rlhfField P ρ τ α sample (u t)) t) :
      ∀ t, HasDerivAt (fun v => rewardOffset a (u v))
        (rlhfField P ρ τ α sample (rewardOffset a (u t))) t := by
    intro t; rw [rlhf_field_offset]
    exact (hd t).add_const ((fun _ => a),0)
  obtain ⟨⟨y,hy0,hy⟩,attract⟩ := global u₀ cent
  refine ⟨⟨fun t => rewardOffset c (y t),by change rewardOffset c (y 0)=_; rw [hy0]; exact recover _,shift y c hy⟩,fun w hw0 hd => ?_⟩
  have lim := attract (fun t => rewardOffset (-c) (w t)) (by simp [hw0,u₀]) (shift w (-c) hd)
  have lifted := lim.add_const ((fun _ : ι => c), (0 : ι → ℝ))
  have joint : Tendsto w atTop (𝓝 ((fun i => s i+c),targetLogits ρ τ s)) := by
    change Tendsto (fun t => rewardOffset c (rewardOffset (-c) (w t))) atTop
      (𝓝 (rewardOffset c (s,targetLogits ρ τ s))) at lifted
    simp_rw [recover] at lifted
    simpa only [rewardOffset,Prod.mk_add_mk,add_zero,Pi.add_def] using lifted
  have sm : Continuous (fun u : ι → ℝ => (softmax u).mass) := by
    unfold softmax; fun_prop (disch := intro z; exact (sum_pos (fun j _ => Real.exp_pos _) univ_nonempty).ne')
  exact ⟨joint,sm.continuousAt.tendsto.comp (continuous_snd.continuousAt.tendsto.comp joint)⟩

/-- Both cases of the fixed-pool / exact-BT convergence proposition, from
every finite reward and logit vector, including uncentered representatives. -/
theorem rlhf_reward_global_any_start (P : ι → ι → ℝ) (hP : Admissible P) (ρ ν : Pool ι)
    {τ α : ℝ} (hτ : 0 < τ) (hα : 0 < α) :
    let converges := fun (sample : (ι → ℝ) → Pool ι) (s : ι → ℝ) =>
      ∀ w₀ : RewardState ι, let c := (∑ i,w₀.1 i)/(Fintype.card ι : ℝ)
      (∃ w : ℝ → RewardState ι, w 0=w₀ ∧ ∀ t,HasDerivAt w (rlhfField P ρ τ α sample (w t)) t) ∧
      ∀ w : ℝ → RewardState ι, w 0=w₀ → (∀ t,HasDerivAt w (rlhfField P ρ τ α sample (w t)) t) →
        Tendsto w atTop (𝓝 ((fun i => s i+c),targetLogits ρ τ s)) ∧
        Tendsto (fun t => (softmax (w t).2).mass) atTop (𝓝 (softmax (targetLogits ρ τ s)).mass)
    (∃ s, IsFit P ν s ∧ converges (fun _ => ν) s) ∧
      (∀ a : ι → ℝ, (∀ i j,link (a i-a j)=P i j) → ∀ ε : ℝ, ∀ h₀ : 0 ≤ ε, ∀ h₁ : ε ≤ 1,
        converges (fun x => mix (softmax x) ν ε h₀ h₁) (center a)) := by
  obtain ⟨⟨s,fit,offline⟩,bt⟩ := rlhf_reward_global P hP ρ ν hτ hα
  exact ⟨⟨s,fit,rlhf_remove_centering offline⟩,fun a ha ε h₀ h₁ => rlhf_remove_centering (bt a ha ε h₀ h₁)⟩

end PreferenceLearning
