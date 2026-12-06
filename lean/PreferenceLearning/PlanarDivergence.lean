import PreferenceLearning.PlanarCurl
import PreferenceLearning.FullStep

namespace PreferenceLearning.Planar
open Finset Set Filter MeasureTheory
open scoped Topology ContDiff

noncomputable def planarZ (ρ : Pool Items) (β : ℝ) (w : Point) :=
  ρ.mass 0*Real.exp (w.1/β)+ρ.mass 1*Real.exp (w.2/β)+ρ.mass 2

noncomputable def policyPair (ρ : Pool Items) (β : ℝ) (w : Point) : Point :=
  (ρ.mass 0*Real.exp (w.1/β)/planarZ ρ β w,ρ.mass 1*Real.exp (w.2/β)/planarZ ρ β w)

noncomputable def planarFlow (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) (β : ℝ)
    (p : Point) := policyPair ρ β (toReward P hP p)-p

noncomputable def logZ (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) (β : ℝ)
    (p : Point) := Real.log (planarZ ρ β (toReward P hP p))

noncomputable def density (p : Point) (w : Point) :=
  p.1*weight w 0+p.2*weight w 1+(1-p.1-p.2)*weight w 2

noncomputable def theta (P : Items → Items → ℝ) (hP : Admissible P) (p d : Point) :=
  let w := toReward P hP p
  scalar P hP p*weight w 0*weight w 1/density p w*(p.2*d.1-p.1*d.2)

private theorem Zpos (ρ : Pool Items) (β : ℝ) (w : Point) : 0 < planarZ ρ β w := by
  unfold planarZ; positivity [ρ.positive 0,ρ.positive 1,ρ.positive 2]

private theorem flow_smooth (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) (β : ℝ)
    {p : Point} (hp : p ∈ triangle) : ContDiffAt ℝ ∞ (planarFlow P hP ρ β) p := by
  have hq : ContDiff ℝ ∞ (policyPair ρ β) := by
    unfold policyPair
    have cZ : ContDiff ℝ ∞ (planarZ ρ β) := by unfold planarZ; fun_prop
    fun_prop (disch := intros; exact (Zpos ..).ne')
  exact (hq.contDiffAt.comp p (toReward_smooth P hP hp)).sub contDiffAt_id

private theorem logZ_smooth (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) (β : ℝ)
    {p : Point} (hp : p ∈ triangle) : ContDiffAt ℝ ∞ (logZ P hP ρ β) p := by
  have cZ : ContDiff ℝ ∞ (planarZ ρ β) := by unfold planarZ; fun_prop
  exact ((cZ.contDiffAt.comp p (toReward_smooth P hP hp))).log (Zpos ..).ne'

/-- The planar vector field used in the divergence computation is the DPO population
response minus the pool, in the report's first two simplex coordinates. -/
theorem planar_flow_eq_dpo (P : Items → Items → ℝ) (hP : Admissible P) (ρ μ : Pool Items)
    (τ : ℝ) (p : Point) (hp : p ∈ triangle) (hm : μ.mass=masses p) :
    planarFlow P hP ρ (4*τ) p = ((dpoResponse P hP ρ τ μ).mass 0,(dpoResponse P hP ρ τ μ).mass 1)-p := by
  have he : poolAt p=μ := Pool.ext ((poolAt_mass hp).trans hm.symm)
  let r := fitted P hP p
  have fit : IsFit P μ r := he ▸ (weighted_ranking P hP (poolAt p)).exists.choose_spec.2.2.1
  let s := fun i => r i-r 2
  have fit' : IsFit P μ s := by simpa [s,IsFit] using fit
  rw [dpo_response_eq_fit hP ρ μ τ fit']
  have formula i := response_formula ρ τ s i
  simp only [targetLogits,softmax_center] at formula
  have f (i) : (response ρ τ s).mass i = _ := formula i
  change policyPair ρ (4*τ) (rewardCoords r)-p = _
  congr 1
  ext <;> simp [policyPair,planarZ,rewardCoords,f,Fin.sum_univ_three,s,mul_div_mul_left _ _ (by norm_num : (4:ℝ)≠0)]

private theorem derivatives (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) {β : ℝ}
    (hβ : 0 < β) {p : Point} (hp : p ∈ triangle) (d : Point) :
    let w := toReward P hP p
    let q := policyPair ρ β w
    let dw := fderiv ℝ (toReward P hP) p d
    let a := fderiv ℝ (logZ P hP ρ β) p d
    let df := fderiv ℝ (planarFlow P hP ρ β) p d
    a = (q.1*dw.1+q.2*dw.2)/β ∧
      df.1 = q.1*(dw.1/β-a)-d.1 ∧ df.2 = q.2*(dw.2/β-a)-d.2 := by
  intro w q dw a df
  let path := fun t : ℝ => p+t • d
  have hd : HasDerivAt path d 0 := by simpa [path] using (((hasDerivAt_id (0:ℝ)).smul_const d).const_add p)
  have h0 : path 0=p := by simp [path]
  let W := fun t => toReward P hP (path t)
  have hW : HasDerivAt W dw 0 :=
    (show HasFDerivAt (toReward P hP) (fderiv ℝ (toReward P hP) p) (path 0) from
      h0 ▸ ((toReward_smooth P hP hp).differentiableAt (by simp)).hasFDerivAt).comp_hasDerivAt (0:ℝ) hd
  have hf : HasDerivAt (fun t => planarFlow P hP ρ β (path t)) df 0 :=
    (show HasFDerivAt (planarFlow P hP ρ β) (fderiv ℝ (planarFlow P hP ρ β) p) (path 0) from
      h0 ▸ ((flow_smooth P hP ρ β hp).differentiableAt (by simp)).hasFDerivAt).comp_hasDerivAt (0:ℝ) hd
  have hl : HasDerivAt (fun t => logZ P hP ρ β (path t)) a 0 :=
    (show HasFDerivAt (logZ P hP ρ β) (fderiv ℝ (logZ P hP ρ β) p) (path 0) from
      h0 ▸ ((logZ_smooth P hP ρ β hp).differentiableAt (by simp)).hasFDerivAt).comp_hasDerivAt (0:ℝ) hd
  have hu : HasDerivAt (fun t => (W t).1) dw.1 0 := hW.fst
  have hv : HasDerivAt (fun t => (W t).2) dw.2 0 := hW.snd
  have w0 : W 0 = w := by simp [W,h0,w]
  let X := ρ.mass 0*Real.exp (w.1/β)
  let Y := ρ.mass 1*Real.exp (w.2/β)
  let Z := planarZ ρ β w
  have dX := ((hu.div_const β).exp).const_mul (ρ.mass 0)
  have dY := ((hv.div_const β).exp).const_mul (ρ.mass 1)
  have dZ := (dX.add dY).add_const (ρ.mass 2)
  have nz : planarZ ρ β (W 0) ≠ 0 := (Zpos ..).ne'
  have der := hl.unique (dZ.log nz)
  have fx : HasDerivAt (fun t => (planarFlow P hP ρ β (path t)).1) df.1 0 := hf.fst
  have fy : HasDerivAt (fun t => (planarFlow P hP ρ β (path t)).2) df.2 0 := hf.snd
  have dx : HasDerivAt (fun t => (path t).1) d.1 0 := hd.fst
  have dy : HasDerivAt (fun t => (path t).2) d.2 0 := hd.snd
  have fx' := fx.unique ((dX.div dZ nz).sub dx)
  have fy' := fy.unique ((dY.div dZ nz).sub dy)
  simp only [Pi.add_apply,w0] at der fx' fy'
  change a = (ρ.mass 0*(Real.exp (w.1/β)*(dw.1/β))+ρ.mass 1*(Real.exp (w.2/β)*(dw.2/β)))/Z at der
  change df.1 = (ρ.mass 0*(Real.exp (w.1/β)*(dw.1/β))*Z-X*_)/Z^2-d.1 at fx'
  change df.2 = (ρ.mass 1*(Real.exp (w.2/β)*(dw.2/β))*Z-Y*_)/Z^2-d.2 at fy'
  change a=(X/Z*dw.1+Y/Z*dw.2)/β ∧ df.1=X/Z*(dw.1/β-a)-d.1 ∧ df.2=Y/Z*(dw.2/β-a)-d.2
  have hz : Z ≠ 0 := (Zpos ..).ne'
  rw [der,fx',fy']
  dsimp only [X,Y]
  constructor
  · ring
  · constructor <;> field_simp [hz,hβ.ne']

noncomputable def divergence (f : Point → Point) (p : Point) :=
  (fderiv ℝ f p (1,0)).1 + (fderiv ℝ f p (0,1)).2

/-- Exact divergence in (x,y), with the common logit shift already eliminated. -/
theorem divergence_identity (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) {β : ℝ}
    (hβ : 0 < β) {p : Point} (hp : p ∈ triangle) :
    let f := planarFlow P hP ρ β
    divergence f p = -2+theta P hP p (f p)/β-fderiv ℝ (logZ P hP ρ β) p (f p) := by
  intro f
  let w := toReward P hP p
  let q := policyPair ρ β w
  let h := weight w
  let D := density p w
  let k := scalar P hP p
  let U := fderiv ℝ (toReward P hP) p (1,0)
  let V := fderiv ℝ (toReward P hP) p (0,1)
  let G := fderiv ℝ (logZ P hP ρ β) p
  have dir : f p = (f p).1 • ((1,0):Point)+(f p).2 • ((0,1):Point) := by ext <;> simp
  have gr : G (f p) = (f p).1*G (1,0)+(f p).2*G (0,1) := by
    conv_lhs => rw [dir,map_add,map_smul,map_smul]
    rfl
  obtain ⟨hD,_,_,ux,uy,vx,vy,_⟩ := reward_jacobian P hP hp
  obtain ⟨gx,dfx,_⟩ := derivatives P hP ρ hβ hp (1,0)
  obtain ⟨gy,_,dfy⟩ := derivatives P hP ρ hβ hp (0,1)
  change divergence f p = -2+k*h 0*h 1/D*(p.2*(f p).1-p.1*(f p).2)/β-G (f p)
  dsimp only [divergence]
  rw [gr,dfx,dfy,gx,gy,ux,uy,vx,vy]
  change _ = -2+k*h 0*h 1/D*(p.2*(q.1-p.1)-p.1*(q.2-p.2))/β-
    ((q.1-p.1)*_+(q.2-p.2)*_)
  dsimp only [k,h,D,w,q,density] at *
  field_simp [hD.ne',hβ.ne']
  ring


/-- Along a period the log-partition differential integrates to zero. -/
theorem divergence_period (P : Items → Items → ℝ) (hP : Admissible P) (ρ : Pool Items) {β : ℝ}
    (hβ : 0 < β) (γ : ℝ → Point) (hγ : ∀ t, γ t ∈ triangle)
    (hd : ∀ t, HasDerivAt γ (planarFlow P hP ρ β (γ t)) t) {T : ℝ} (hper : γ T = γ 0) :
    (∫ t in (0:ℝ)..T, divergence (planarFlow P hP ρ β) (γ t)) =
      -2*T + (1/β)*∫ t in (0:ℝ)..T, theta P hP (γ t) (planarFlow P hP ρ β (γ t)) := by
  let f := planarFlow P hP ρ β
  let g := logZ P hP ρ β
  let l := fun t => fderiv ℝ g (γ t) (f (γ t))
  let θ := fun t => theta P hP (γ t) (f (γ t))
  have cf (t : ℝ) : ContinuousAt (fun u => f (γ u)) t := (flow_smooth P hP ρ β (hγ t)).continuousAt.comp (hd t).continuousAt
  have cg (t : ℝ) : ContDiffAt ℝ ∞ g (γ t) := logZ_smooth P hP ρ β (hγ t)
  have cl : Continuous l := continuous_iff_continuousAt.mpr fun t =>
    (((cg t).continuousAt_fderiv (by simp)).comp (hd t).continuousAt).clm_apply (cf t)
  have cθ : Continuous θ := by
    apply continuous_iff_continuousAt.mpr
    intro t
    have cw := (toReward_smooth P hP (hγ t)).continuousAt.comp (hd t).continuousAt
    have ck := (scalar_smooth P hP (hγ t)).continuousAt.comp (hd t).continuousAt
    have cs (i) : ContinuousAt (fun u => edgeScores (toReward P hP (γ u)) i) t := by
      exact (edge_smooth i).continuous.continuousAt.comp cw
    have wh (i) : ContinuousAt (fun u => weight (toReward P hP (γ u)) i) t := by
      apply ((cs i).mul (continuousAt_const.sub (cs i))).inv₀
      exact (inv_pos.mp (weight_pos _ _)).ne'
    have hz : density (γ t) (toReward P hP (γ t)) ≠ 0 := (reward_jacobian P hP (hγ t)).1.ne'
    have cp := (hd t).continuousAt
    dsimp only [θ,theta,density]
    exact (((ck.mul (wh 0)).mul (wh 1)).div
      (((cp.fst.mul (wh 0)).add (cp.snd.mul (wh 1))).add
        (((continuousAt_const.sub cp.fst).sub cp.snd).mul (wh 2))) hz).mul
      ((cp.snd.mul (cf t).fst).sub (cp.fst.mul (cf t).snd))
  have I : (∫ t in (0:ℝ)..T, l t) = 0 := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => g (γ t)) _ (cl.intervalIntegrable 0 T),hper,sub_self]
    exact fun t _ => ((cg t).differentiableAt (by simp)).hasFDerivAt.comp_hasDerivAt t (hd t)
  calc
    _ = ∫ t in (0:ℝ)..T, ((-2:ℝ)+(1/β)*θ t)-l t := by
      apply intervalIntegral.integral_congr
      intro t _
      have h := divergence_identity P hP ρ hβ (hγ t)
      simpa only [θ,l,f,g,div_eq_mul_inv,one_mul,mul_one,mul_comm] using h
    _ = _ := by
      have c : IntervalIntegrable (fun _ : ℝ => (-2:ℝ)) volume 0 T := intervalIntegrable_const
      have b := (cθ.intervalIntegrable (μ := volume) 0 T).const_mul (1/β)
      rw [intervalIntegral.integral_sub (c.add b) (cl.intervalIntegrable 0 T),
        I,sub_zero,intervalIntegral.integral_add c b,
        intervalIntegral.integral_const,intervalIntegral.integral_const_mul]
      simp [θ,f,mul_comm]

end PreferenceLearning.Planar
