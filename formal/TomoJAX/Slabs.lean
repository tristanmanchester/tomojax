import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Perspective row windows in recon/_cone_slabs.py. In normalized box
coordinates, both signed depth and the row numerator are affine. Divide
depth_along by the source-to-detector scale to orient depth positively. -/
namespace TomoJAX.Slabs
noncomputable section

structure Affine where
  offset : ℝ
  dx : ℝ
  dy : ℝ
  dz : ℝ

def Affine.eval (a : Affine) (x y z : ℝ) :=
  a.offset + a.dx * x + a.dy * y + a.dz * z

/-- Cross-multiplication keeps all three tests affine in x,y,z. -/
def within (lo hi n d : ℝ) := 0 < d ∧ lo * d ≤ n ∧ n ≤ hi * d

private theorem segment {lo hi n m d e t : ℝ}
    (a : within lo hi n d) (b : within lo hi m e) (h : 0 ≤ t ∧ t ≤ 1) :
    within lo hi ((1-t)*n + t*m) ((1-t)*d + t*e) := by
  obtain ⟨da, la, ha⟩ := a
  obtain ⟨db, lb, hb⟩ := b
  have ht := sub_nonneg.mpr h.2
  refine ⟨?_, ?_, ?_⟩
  · rcases h.1.eq_or_lt with zero | pos
    · simpa [← zero] using da
    exact add_pos_of_nonneg_of_pos (mul_nonneg ht da.le) (mul_pos pos db)
  · linarith only [mul_le_mul_of_nonneg_left la ht, mul_le_mul_of_nonneg_left lb h.1]
  · linarith only [mul_le_mul_of_nonneg_left ha ht, mul_le_mul_of_nonneg_left hb h.1]

def corner (t : ℝ) := t = 0 ∨ t = 1

/-- The expanded slab is the unit cube in local coordinates. Interpolate
the numerator and depth separately, never the projected rows. -/
theorem box (n d : Affine) {lo hi x y z : ℝ}
    (corners : ∀ i j k, corner i → corner j → corner k →
      within lo hi (n.eval i j k) (d.eval i j k))
    (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1) (hz : 0 ≤ z ∧ z ≤ 1) :
    within lo hi (n.eval x y z) (d.eval x y z) := by
  have edge (i j : ℝ) (hi' : corner i) (hj : corner j) :
      within lo hi (n.eval i j z) (d.eval i j z) := by
    convert segment (corners i j 0 hi' hj (.inl rfl)) (corners i j 1 hi' hj (.inr rfl)) hz
      using 1 <;> unfold Affine.eval <;> ring
  have face (i : ℝ) (h : corner i) : within lo hi (n.eval i y z) (d.eval i y z) := by
    convert segment (edge i 0 h (.inl rfl)) (edge i 1 h (.inr rfl)) hy
      using 1 <;> unfold Affine.eval <;> ring
  convert segment (face 0 (.inl rfl)) (face 1 (.inr rfl)) hx
    using 1 <;> unfold Affine.eval <;> ring

def window (nv : ℤ) (lo hi : ℝ) (behind : Bool) : ℤ × ℤ :=
  if behind then (0, nv) else
    let first := max 0 (min (nv - 1) (⌊lo⌋ - 1))
    (first, max (first + 1) (min nv (⌈hi⌉ + 2)))

/-- If any corner crosses the source plane the full detector is safe.
Otherwise allow one row of discrepancy between geometry and arithmetic. -/
theorem covers (n d : Affine) {lo hi x y z : ℝ} {nv row : ℤ} (behind : Bool)
    (detector : 0 ≤ row ∧ row < nv)
    (corners : behind = false → ∀ i j k, corner i → corner j → corner k →
      within lo hi (n.eval i j k) (d.eval i j k))
    (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1) (hz : 0 ≤ z ∧ z ≤ 1)
    (margin : behind = false → |row - n.eval x y z / d.eval x y z| ≤ 1) :
    (window nv lo hi behind).1 ≤ row ∧ row < (window nv lo hi behind).2 := by
  cases behind
  · obtain ⟨pos, low, high⟩ := box n d (corners rfl) hx hy hz
    obtain ⟨under, over⟩ := abs_le.mp (margin rfl)
    have lower : (⌊lo⌋ : ℝ) - 1 ≤ row := by
      linarith [Int.floor_le lo, (le_div_iff₀ pos).mpr low]
    have upper : (row : ℝ) ≤ ⌈hi⌉ + 1 := by
      linarith [Int.le_ceil hi, (div_le_iff₀ pos).mpr high]
    have h₁ : ⌊lo⌋ - 1 ≤ row := by exact_mod_cast lower
    have h₂ : row ≤ ⌈hi⌉ + 1 := by exact_mod_cast upper
    simp only [window, Bool.false_eq_true, if_false]
    omega
  · exact detector
end
end TomoJAX.Slabs
