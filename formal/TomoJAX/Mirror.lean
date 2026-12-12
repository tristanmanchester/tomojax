import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace TomoJAX.Mirror
noncomputable section

/-- Signed physical u at zero-based column j. -/
def u (mid pitch offset j : ℝ) := (j - mid) * pitch + offset

/-- Object coordinates after applying the inverse view rotation. -/
def point (c s x y z : ℝ) := (c*x + s*y, -s*x + c*y, z)

theorem opposed (mid pitch offset j c s y z : ℝ) (hp : 0 < pitch) :
    let axis := mid - offset / pitch
    point (-c) (-s) (u mid pitch offset (2*axis - j)) (-y) z =
      point c s (u mid pitch offset j) y z := by
  intro axis
  have reflect : u mid pitch offset (2*axis - j) = -u mid pitch offset j := by
    unfold u axis
    field_simp
    ring
  rw [reflect]
  simp [point]

/-- At the central column take opposite sources at y = ±2 and detector
height 1 at source-to-detector distance 4. At y = 1 the rays miss by 1/2.
Only the central row gives identical lines. -/
theorem cone :
    (1 : ℝ) * (1 + 2) / 4 ≠ 1 * (2 - 1) / 4 ∧
    ∀ h : ℝ, (∀ y : ℝ, h * (y + 2) / 4 = h * (2 - y) / 4) ↔ h = 0 := by
  constructor
  · norm_num
  intro h
  constructor
  · intro same
    linarith [same 1]
  · rintro rfl y
    simp

end
end TomoJAX.Mirror
