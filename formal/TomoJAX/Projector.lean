import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Plane Joseph interpolation. Compare joseph.py with joseph_sampling.cuh
and the distance-based weights in joseph_gather.cuh. -/
namespace TomoJAX.Projector
open Finset
noncomputable section

def taps : Finset ℤ := {-1, 0, 1, 2}

/-- Signed forward coefficients at the four offsets from floor(q).
Linear interpolation uses just the middle pair. -/
def tap (cubic : Bool) (t : ℝ) (i : ℤ) : ℝ :=
  if cubic then
    if i = -1 then -(1/2) * t * (1-t)^2
    else if i = 0 then 1 + t^2 * (3/2*t - 5/2)
    else if i = 1 then t * (1/2 + t * (2 - 3/2*t))
    else if i = 2 then -(1/2) * t^2 * (1-t)
    else 0
  else if i = 0 then 1-t else if i = 1 then t else 0

def kernel (cubic : Bool) (r : ℝ) : ℝ :=
  if cubic then
    if r < 1 then 1 + r^2 * (3/2*r - 5/2)
    else if r < 2 then -(1/2) * (r-1) * (r-2)^2
    else 0
  else max (1-r) 0

private theorem inner (cubic : Bool) {r : ℝ} (h : r ≤ 1) :
    kernel cubic r = if cubic then 1 + r^2 * (3/2*r - 5/2) else 1-r := by
  cases cubic
  · simp [kernel, max_eq_left (sub_nonneg.mpr h)]
  rcases h.eq_or_lt with rfl | lt
  · norm_num [kernel]
  · simp [kernel, lt]

private theorem outer (cubic : Bool) {r : ℝ} (h : 1 ≤ r) (h' : r ≤ 2) :
    kernel cubic r = if cubic then -(1/2) * (r-1) * (r-2)^2 else 0 := by
  cases cubic
  · simp [kernel, max_eq_right (sub_nonpos.mpr h)]
  rcases h'.eq_or_lt with rfl | lt
  · norm_num [kernel]
  · simp [kernel, not_lt.mpr h, lt]

theorem weights (cubic : Bool) (t : ℝ) (lo : 0 ≤ t) (hi : t < 1) (i : ℤ) :
    (if i ∈ taps then tap cubic t i else 0) = kernel cubic |t - i| := by
  by_cases hm : i = -1
  · subst i
    rw [abs_of_nonneg (by push_cast; linarith), outer _ (by push_cast; linarith)
      (by push_cast; linarith)]
    cases cubic <;> norm_num [taps, tap]
    ring_nf
    simp
  by_cases h0 : i = 0
  · subst i
    rw [abs_of_nonneg (by push_cast; linarith), inner _ (by push_cast; linarith)]
    cases cubic <;> norm_num [taps, tap]
  by_cases h1 : i = 1
  · subst i
    rw [abs_of_nonpos (by push_cast; linarith), inner _ (by push_cast; linarith)]
    cases cubic <;> norm_num [taps, tap]
    ring
  by_cases h2 : i = 2
  · subst i
    rw [abs_of_nonpos (by push_cast; linarith), outer _ (by push_cast; linarith)
      (by push_cast; linarith)]
    cases cubic <;> norm_num [taps, tap]
    ring
  have far : 2 ≤ |t - (i : ℝ)| := by
    rcases (show i ≤ -2 ∨ 3 ≤ i by omega) with l | r
    · have h : (i : ℝ) ≤ -2 := by exact_mod_cast l
      linarith [le_abs_self (t - i)]
    · have h : (3 : ℝ) ≤ i := by exact_mod_cast r
      linarith [neg_le_abs (t - i)]
  simp [taps, hm, h0, h1, h2, kernel, not_lt.mpr far,
    show ¬ |t - (i : ℝ)| < 1 by linarith, max_eq_right (show 1 - |t - (i : ℝ)| ≤ 0 by linarith)]

theorem stencil (cubic : Bool) (q : ℝ) (b : ℤ) :
    (∑ i ∈ taps, if b - ⌊q⌋ = i then tap cubic (q - ⌊q⌋) i else 0) =
      kernel cubic |q - b| := by
  rw [sum_ite_eq, weights cubic _ (sub_nonneg.mpr (Int.floor_le q))
    (by linarith [Int.lt_floor_add_one q])]
  push_cast
  ring_nf

/-- Each ray chooses its own marching axis. k,b,c are the voxel coordinates
in that order. qb,qc are the continuous sample position on each plane. -/
structure Ray (V K : Type) where
  k : V → K
  b : V → ℤ
  c : V → ℤ
  qb : K → ℝ
  qc : K → ℝ
  path : ℝ

variable {V K R : Type} [Fintype V] [Fintype K] [DecidableEq K] [Fintype R]

/-- A tap outside the volume has no matching voxel and reads zero. -/
def sample (r : Ray V K) (x : V → ℝ) (k : K) (i j : ℤ) :=
  ∑ v, if r.k v = k ∧ r.b v - ⌊r.qb k⌋ = i ∧ r.c v - ⌊r.qc k⌋ = j then x v else 0

def forward (cubic : Bool) (x : V → ℝ) (r : Ray V K) :=
  ∑ k, ∑ i ∈ taps, ∑ j ∈ taps, sample r x k i j *
    tap cubic (r.qb k - ⌊r.qb k⌋) i * tap cubic (r.qc k - ⌊r.qc k⌋) j * r.path

def weight (cubic : Bool) (r : Ray V K) (v : V) :=
  kernel cubic |r.qb (r.k v) - r.b v| * kernel cubic |r.qc (r.k v) - r.c v| * r.path

/-- Each voxel independently visits its candidate detector pixels. -/
def gather (cubic : Bool) (rays : R → Ray V K) (visits : V → Finset R) (y : R → ℝ) (v : V) :=
  ∑ p ∈ visits v, y p * weight cubic (rays p) v

theorem expand (cubic : Bool) (x : V → ℝ) (r : Ray V K) :
    forward cubic x r = ∑ v, x v * weight cubic r v := by
  unfold forward sample
  simp only [sum_mul]
  -- Bring the voxel sum outside all three loops.
  conv_lhs =>
    arg 2; ext k; arg 2; ext i; rw [sum_comm]
  conv_lhs =>
    arg 2; ext k; rw [sum_comm]
  rw [sum_comm]
  apply sum_congr rfl
  intro v _
  rw [sum_eq_single (r.k v)]
  · unfold weight
    rw [← stencil, ← stencil]
    simp only [sum_mul, mul_sum]
    conv_rhs => rw [sum_comm]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    by_cases b : r.b v - ⌊r.qb (r.k v)⌋ = i <;>
      by_cases c : r.c v - ⌊r.qc (r.k v)⌋ = j <;> simp [b, c]
    ring
  · intro k _ h
    simp [Ne.symm h]
  · simp

/-- Any pruning that omits only zero weights preserves the exact transpose.
Taking visits v = univ discharges the support obligation immediately. -/
theorem adjoint (cubic : Bool) (rays : R → Ray V K) (visits : V → Finset R)
    (support : ∀ v p, p ∉ visits v → weight cubic (rays p) v = 0)
    (x : V → ℝ) (y : R → ℝ) :
    ∑ p, forward cubic x (rays p) * y p = ∑ v, x v * gather cubic rays visits y v := by
  simp only [expand, sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro v _
  rw [← sum_subset (subset_univ (visits v)) (fun p _ h => by rw [support v p h]; ring),
    gather, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

def radius (cubic : Bool) : ℝ := if cubic then 2 else 1

private theorem active {q b : ℝ} {cubic : Bool} (h : kernel cubic |q - b| ≠ 0) :
    b - radius cubic < q ∧ q < b + radius cubic := by
  have inside : |q - b| < radius cubic := by
    by_contra! far
    apply h
    cases cubic
    · simp [radius] at far
      simp [kernel, max_eq_right (sub_nonpos.mpr far)]
    · simp [radius] at far
      simp [kernel, not_lt.mpr far, show ¬ |q-b| < 1 by linarith]
  obtain ⟨hl, hu⟩ := abs_lt.mp inside
  constructor <;> linarith

/-- It suffices to visit the open support rectangle. An implementation may
overestimate either interval, including on an entire tile of voxels. -/
theorem clipped (cubic : Bool) (rays : R → Ray V K) (visits : V → Finset R)
    (covers : ∀ v p, let r := rays p; let k := r.k v
      (r.b v : ℝ) - radius cubic < r.qb k → r.qb k < r.b v + radius cubic →
      (r.c v : ℝ) - radius cubic < r.qc k → r.qc k < r.c v + radius cubic →
      p ∈ visits v)
    (x : V → ℝ) (y : R → ℝ) :
    ∑ p, forward cubic x (rays p) * y p = ∑ v, x v * gather cubic rays visits y v := by
  apply adjoint
  intro v p omitted
  by_contra h
  have pair := left_ne_zero_of_mul h
  obtain ⟨bl, bh⟩ := active (left_ne_zero_of_mul pair)
  obtain ⟨cl, ch⟩ := active (right_ne_zero_of_mul pair)
  exact omitted (covers v p bl bh cl ch)
end
end TomoJAX.Projector
