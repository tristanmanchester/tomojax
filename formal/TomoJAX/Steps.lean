import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! Quadratic-form certificate for the automatic choices in _spdhg_steps.py. -/
namespace TomoJAX.Steps
open Finset
noncomputable section

variable {I V D : Type} [Fintype I] [Fintype V] [Fintype D]

def energy (x : V → ℝ) := ∑ j, (x j)^2

/-- I indexes the actual rows of one block, excluding any padding. -/
theorem schur (A : I → V → ℝ) (x : V → ℝ) {R B : ℝ} (hR : 0 ≤ R)
    (pos : ∀ i j, 0 ≤ A i j) (rows : ∀ i, ∑ j, A i j ≤ R)
    (cols : ∀ j, ∑ i, A i j ≤ B) :
    energy (fun i => ∑ j, A i j * x j) ≤ R * B * energy x := by
  calc
    _ ≤ ∑ i, R * ∑ j, A i j * (x j)^2 := by
      apply sum_le_sum
      intro i _
      have hg : ∀ j ∈ univ, 0 ≤ A i j * (x j)^2 :=
        fun j _ => mul_nonneg (pos i j) (sq_nonneg _)
      exact (sum_sq_le_sum_mul_sum_of_sq_eq_mul univ (fun j _ => pos i j) hg
        (fun j _ => by ring)).trans (mul_le_mul_of_nonneg_right (rows i) (sum_nonneg hg))
    _ ≤ _ := by
      rw [← mul_sum, sum_comm, mul_assoc]
      apply mul_le_mul_of_nonneg_left _ hR
      rw [energy, mul_sum]
      exact sum_le_sum fun j _ => by
        rw [← sum_mul]
        exact mul_le_mul_of_nonneg_right (cols j) (sq_nonneg _)

/-- A shift wraps at the boundary, but only interior edges contribute to grad3. -/
def tv (c : D → ℝ) (shift : D → Equiv.Perm V) (edges : D → Finset V) (x : V → ℝ) :=
  ∑ d, ∑ j ∈ edges d, (c d * (x (shift d j) - x j))^2

theorem differences (c : D → ℝ) (shift : D → Equiv.Perm V) (edges : D → Finset V)
    (x : V → ℝ) :
    tv c shift edges x ≤ 4 * (∑ d, (c d)^2) * energy x := by
  rw [tv, mul_sum, sum_mul]
  apply sum_le_sum
  intro d _
  calc
    _ ≤ ∑ j, (c d * (x (shift d j) - x j))^2 :=
      sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)
    _ ≤ ∑ j, 2 * (c d)^2 * ((x (shift d j))^2 + (x j)^2) := by
      apply sum_le_sum
      intro j _
      nlinarith only [sq_nonneg (c d * (x (shift d j) + x j))]
    _ = _ := by
      rw [← mul_sum, sum_add_distrib, Equiv.sum_comp (shift d) (fun j => (x j)^2), energy]
      ring

/-- With uniform block sampling, 1/p = blocks. Path can be the positive
voxel scale fallback when the block has zero sensitivity. The length
calibration is arbitrary as long as it is positive. -/
theorem automatic (A : I → V → ℝ) (x : V → ℝ)
    (c : D → ℝ) (shift : D → Equiv.Perm V) (edges : D → Finset V)
    {path B peak blocks length weight ratio : ℝ}
    (hp : 0 < path) (hb : 0 ≤ B) (hm : 0 < peak) (hn : 0 < blocks)
    (hl : 0 < length) (hw : 0 ≤ weight) (hr : 0 ≤ ratio)
    (pos : ∀ i j, 0 ≤ A i j) (rows : ∀ i, ∑ j, A i j ≤ path)
    (cols : ∀ j, ∑ i, A i j ≤ B) (scales : ∀ d, 0 ≤ c d ∧ c d ≤ peak) :
    let ρ : ℝ := 99 / 100
    let denom := length * (weight * B + 2 * (∑ d, c d) * ratio)
    let τ := ρ / (if denom = 0 then length^2 else denom)
    let σ := ρ * length * weight / (blocks * path)
    let σtv := ρ * length * ratio / (2 * peak)
    τ * (σ * blocks * energy (fun i => ∑ j, A i j * x j) + σtv * tv c shift edges x)
      ≤ ρ^2 * energy x := by
  intro ρ denom τ σ σtv
  have he : 0 ≤ energy x := sum_nonneg fun _ _ => sq_nonneg _
  have hs : 0 ≤ ∑ d, c d := sum_nonneg fun d _ => (scales d).1
  have hd : 0 ≤ denom := by unfold denom; positivity
  have hρ : 0 < ρ := by unfold ρ; norm_num
  have hg : tv c shift edges x ≤ 4 * (peak * ∑ d, c d) * energy x := by
    refine (differences c shift edges x).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left ?_ (by norm_num)) he)
    rw [mul_sum]
    exact sum_le_sum fun d _ => by
      rw [sq]
      exact mul_le_mul_of_nonneg_right (scales d).2 (scales d).1
  have ht : 0 < (if denom = 0 then length^2 else denom) := by
    split
    · positivity
    · exact lt_of_le_of_ne hd (Ne.symm (by assumption))
  calc
    _ ≤ τ * (σ * blocks * (path * B * energy x) +
        σtv * (4 * (peak * ∑ d, c d) * energy x)) := by
      apply mul_le_mul_of_nonneg_left _ (div_pos hρ ht).le
      exact add_le_add
        (mul_le_mul_of_nonneg_left (schur A x hp.le pos rows cols) (by unfold σ; positivity))
        (mul_le_mul_of_nonneg_left hg (by unfold σtv; positivity))
    _ = τ * (ρ * denom * energy x) := by
      congr 1
      unfold σ σtv denom
      field_simp
      ring
    _ ≤ _ := by
      unfold τ
      split
      · rename_i h
        rw [h, mul_zero, zero_mul, mul_zero]
        positivity
      · field_simp
        exact le_of_eq (by ring)
end
end TomoJAX.Steps
