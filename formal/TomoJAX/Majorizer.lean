import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

/-! The diagonal bound in alignment/_joint/_projection.py for signed projectors. -/
namespace TomoJAX.Majorizer
open Finset
noncomputable section

variable {I P V : Type} [Fintype I] [Fintype P] [Fintype V]

/-- Apply the residual filter K to the signed operator or its absolute weights. -/
def filtered (K : I → P → ℝ) (A : P → V → ℝ) (i : I) (j : V) :=
  ∑ p, K i p * A p j

def envelope (K : I → P → ℝ) (A : P → V → ℝ) (i : I) (j : V) :=
  ∑ p, K i p * |A p j|

omit [Fintype I] [Fintype V] in
theorem dominates (K : I → P → ℝ) (A : P → V → ℝ) (hk : ∀ i p, 0 ≤ K i p)
    (i : I) (j : V) : |filtered K A i j| ≤ envelope K A i j := by
  unfold filtered envelope
  refine (abs_sum_le_sum_abs ..).trans ?_
  apply sum_le_sum
  intro p _
  simp [abs_mul, abs_of_nonneg (hk i p)]

/-- Diagonal D = Bᵀ W B 1 with B = K |A|. -/
def diagonal (B : I → V → ℝ) (w : I → ℝ) (j : V) :=
  ∑ i, B i j * (w i * ∑ k, B i k)

/-- D bounds the weighted normal matrix of K A in every direction x.
Neither A nor x needs to be nonnegative. -/
theorem majorizes (K : I → P → ℝ) (A : P → V → ℝ) (w : I → ℝ) (x : V → ℝ)
    (hk : ∀ i p, 0 ≤ K i p) (hw : ∀ i, 0 ≤ w i) :
    ∑ i, w i * (∑ j, filtered K A i j * x j)^2 ≤
    ∑ j, diagonal (envelope K A) w j * (x j)^2 := by
  let B := envelope K A
  have hb (i : I) (j : V) : 0 ≤ B i j := (abs_nonneg _).trans (dominates K A hk i j)
  simp only [diagonal, sum_mul]
  rw [sum_comm (f := fun j i => B i j * (w i * ∑ k, B i k) * (x j)^2)]
  apply sum_le_sum
  intro i _
  have bound : |∑ j, filtered K A i j * x j| ≤ ∑ j, B i j * |x j| := by
    refine (abs_sum_le_sum_abs ..).trans ?_
    apply sum_le_sum
    intro j _
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (dominates K A hk i j) (abs_nonneg _)
  have row : (∑ j, filtered K A i j * x j)^2 ≤ (∑ j, B i j) * ∑ j, B i j * (x j)^2 := by
    rw [← sq_abs]
    refine (pow_le_pow_left₀ (abs_nonneg _) bound 2).trans ?_
    apply sum_sq_le_sum_mul_sum_of_sq_eq_mul univ (fun j _ => hb i j)
      (fun j _ => mul_nonneg (hb i j) (sq_nonneg _))
    intro j _
    rw [mul_pow, sq_abs]
    ring
  refine (mul_le_mul_of_nonneg_left row (hw i)).trans_eq ?_
  rw [mul_sum, mul_sum]
  exact sum_congr rfl fun j _ => by dsimp [B]; ring
end
end TomoJAX.Majorizer
