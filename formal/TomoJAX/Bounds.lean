import TomoJAX.Projector

/-! Outer detector bounds in joseph_gather.cuh, before the row search. -/
namespace TomoJAX.Bounds
open Finset Projector
noncomputable section

/-- One row of the inverse plane map, for either detector axis.
lo and hi enclose the projected centers of all voxels sharing the box. -/
structure Axis where
  pixel : ℤ
  count : ℤ
  ib : ℝ
  ic : ℝ
  lo : ℝ
  hi : ℝ
  pad : ℝ

def Axis.inside (a : Axis) (r : ℝ) : Prop :=
  let width := (|a.ib| + |a.ic|) * r
  max (⌊a.lo - width - a.pad⌋ + 1) 0 ≤ a.pixel ∧
    a.pixel < min ⌈a.hi + width + a.pad⌉ a.count

/-- hb,hc are plane offsets. An exact inverse has zero residual.
A perturbed inverse needs a pad that covers its residual in detector pixels. -/
def Axis.valid (a : Axis) (b c qb qc hb hc : ℝ) : Prop :=
  let center := a.ib * (b - hb) + a.ic * (c - hc)
  0 ≤ a.pixel ∧ a.pixel < a.count ∧ 0 < |a.ib| + |a.ic| ∧
  a.lo ≤ center ∧ center ≤ a.hi ∧
  |a.pixel - (a.ib * (qb - hb) + a.ic * (qc - hc))| ≤ a.pad

theorem contains (a : Axis) {b c qb qc hb hc r : ℝ}
    (valid : a.valid b c qb qc hb hc) (sb : |qb - b| < r) (sc : |qc - c| < r) :
    a.inside r := by
  obtain ⟨first, last, nonzero, lo, hi, err⟩ := valid
  have bound : |a.ib * (qb - b) + a.ic * (qc - c)| < r * (|a.ib| + |a.ic|) := by
    refine (abs_add_le ..).trans_lt ?_
    rw [abs_mul, abs_mul, mul_comm r, add_mul]
    rcases lt_or_eq_of_le (abs_nonneg a.ib) with pos | zero
    · exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left sb pos)
        (mul_le_mul_of_nonneg_left sc.le (abs_nonneg _))
    · exact add_lt_add_of_le_of_lt (mul_le_mul_of_nonneg_left sb.le (abs_nonneg _))
        (mul_lt_mul_of_pos_left sc (by linarith))
  obtain ⟨left, right⟩ := abs_lt.mp bound
  obtain ⟨under, over⟩ := abs_le.mp err
  refine ⟨max_le (Int.add_one_le_of_lt (Int.floor_lt.mpr ?_)) first,
    lt_min (Int.lt_ceil.mpr ?_) last⟩ <;> linarith

variable {V K R : Type} [Fintype V] [Fintype K] [DecidableEq K] [Fintype R]

def visits (cubic : Bool) (u v : V → R → Axis) (i : V) : Finset R := by
  classical
  exact univ.filter fun p => (u i p).inside (radius cubic) ∧ (v i p).inside (radius cubic)

/-- Discharge Projector.clipped's coverage condition for the two-axis box. -/
theorem boxed (cubic : Bool) (rays : R → Ray V K) (u v : V → R → Axis)
    (maps : ∀ i p, let a := rays p; let k := a.k i
      ∃ hb hc, (u i p).valid (a.b i) (a.c i) (a.qb k) (a.qc k) hb hc ∧
        (v i p).valid (a.b i) (a.c i) (a.qb k) (a.qc k) hb hc)
    (x : V → ℝ) (y : R → ℝ) :
    ∑ p, forward cubic x (rays p) * y p =
      ∑ i, x i * gather cubic rays (visits cubic u v) y i := by
  classical
  apply clipped
  intro i p a k blo bhi clo chi
  obtain ⟨hb, hc, hu, hv⟩ := maps i p
  unfold visits
  apply mem_filter.mpr
  refine ⟨mem_univ _, contains _ hu ?_ ?_, contains _ hv ?_ ?_⟩ <;>
    rw [abs_lt] <;> constructor <;> linarith
end
end TomoJAX.Bounds
