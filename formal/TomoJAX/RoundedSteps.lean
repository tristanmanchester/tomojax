import TomoJAX.Steps

namespace TomoJAX.RoundedSteps
open Steps Finset
noncomputable section

/-- Upper factor for each of the two sensitivities and the two step sizes. -/
def f : ℝ := 201/200

/-- Lower enclosure for a sum of nonnegative terms. Each such term
survives a path of at most k roundings, each with relative loss ≤ 2⁻²⁴.
The condition can also be checked directly against a reference sum. -/
theorem sensitivity {I : Type} [Fintype I] (w : I → ℝ) (k : ℕ) {measured : ℝ}
    (hk : k ≤ 83000) (pos : ∀ i, 0 ≤ w i)
    (stored : ∑ i, (1 - 1/16777216 : ℝ)^k * w i ≤ measured) :
    ∑ i, w i ≤ f*measured := by
  have bern (l : ℕ) : 1 - (l : ℝ)/16777216 ≤ (1 - 1/16777216 : ℝ)^l := by
    induction l with
    | zero => norm_num
    | succ i ih =>
      rw [pow_succ, Nat.cast_succ]
      nlinarith only [ih, show 0 ≤ (i : ℝ) by positivity]
  have hk' : (k : ℝ) ≤ 83000 := by exact_mod_cast hk
  have hf : 1 ≤ f * (1 - 1/16777216 : ℝ)^k := by
    unfold f
    linarith only [bern k, hk']
  rw [← mul_sum] at stored
  exact (one_mul (∑ i, w i)) ▸ calc
    1 * (∑ i, w i) ≤ _ := mul_le_mul_of_nonneg_right hf (sum_nonneg fun i _ => pos i)
    _ = f * ((1 - 1/16777216 : ℝ)^k * ∑ i, w i) := mul_assoc ..
    _ ≤ _ := mul_le_mul_of_nonneg_left stored (by norm_num [f])

/-- Scalar part of Steps.automatic, before the final casts. -/
theorem nominal {path B peak m length weight ratio total : ℝ}
    (hp : 0 < path) (hm : 0 < peak) (hn : 0 < m) (hl : 0 < length) :
    let ρ : ℝ := 99/100
    let denom := length * (weight * B + 2 * total * ratio)
    let t := ρ / (if denom = 0 then length^2 else denom)
    let s := ρ * length * weight / (m * path)
    let v := ρ * length * ratio / (2 * peak)
    t * (s*m*path*B + v*(4*peak*total)) ≤ ρ^2 := by
  intro ρ denom t s v
  have h : s*m*path*B + v*(4*peak*total) = ρ * denom := by
    unfold s v denom
    field_simp
    ring
  rw [h]
  unfold t
  split
  · rename_i h
    rw [h, mul_zero, mul_zero]
    exact sq_nonneg _
  · field_simp
    exact le_of_eq (by ring)

variable {I V D : Type} [Fintype I] [Fintype V] [Fintype D]

/-- R,B are measured maxima over real entries. G bounds the ideal TV norm
squared. The squared norm of the stored scales can increase by f². -/
theorem stable (A : I → V → ℝ) (x : V → ℝ)
    (c : D → ℝ) (shift : D → Equiv.Perm V) (edges : D → Finset V)
    {R B G m t s v τ σ ν : ℝ}
    (hr : 0 ≤ R) (hm : 0 < m)
    (ht : 0 ≤ τ) (hs : 0 ≤ σ) (hv : 0 ≤ ν)
    (rt : τ ≤ f*t) (rs : σ ≤ f*s) (rv : ν ≤ f*v)
    (pos : ∀ i j, 0 ≤ A i j) (rows : ∀ i, ∑ j, A i j ≤ f*R)
    (cols : ∀ j, ∑ i, A i j ≤ f*B) (scales : 4 * (∑ d, (c d)^2) ≤ f^2*G)
    (nominal : t * (s*m*R*B + v*G) ≤ (99/100 : ℝ)^2) :
    τ * (σ*m*energy (fun i => ∑ j, A i j * x j) + ν*tv c shift edges x) ≤
      (f^4 * (99/100)^2) * energy x ∧ f^4 * (99/100)^2 < 1 := by
  have hf : 0 < f := by norm_num [f]
  have hx : 0 ≤ energy x := sum_nonneg fun _ _ => sq_nonneg _
  have g := (differences c shift edges x).trans (mul_le_mul_of_nonneg_right scales hx)
  have a := schur A x (mul_nonneg hf.le hr) pos rows cols
  have ha : 0 ≤ energy (fun i => ∑ j, A i j * x j) := sum_nonneg fun _ _ => sq_nonneg _
  have htv : 0 ≤ tv c shift edges x := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨?_, by norm_num [f]⟩
  calc
    _ ≤ (f*t) * ((f*s)*m*(f*R*(f*B)*energy x) + (f*v)*(f^2*G*energy x)) := by
      exact mul_le_mul rt (add_le_add
        (mul_le_mul (mul_le_mul_of_nonneg_right rs hm.le) a ha
          (mul_nonneg (hs.trans rs) hm.le))
        (mul_le_mul rv g htv (hv.trans rv))) (by positivity) (ht.trans rt)
    _ = f^4 * (t * (s*m*R*B + v*G)) * energy x := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left nominal
      (by positivity)) hx

end
end TomoJAX.RoundedSteps
