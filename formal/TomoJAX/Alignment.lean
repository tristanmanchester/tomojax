import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-! Block elimination and the two passes of _spline_solve.py over ℝ. -/
namespace TomoJAX.Alignment
open Matrix
noncomputable section

variable {X Z V : Type} [Fintype X] [Fintype Z] [Fintype V] [DecidableEq X]

/-- The extra endpoint force supplies exactly the missing jump energy
at the join, including the zero weight case (s is the square root weight). -/
theorem jump (s l r t : ℝ) :
    t * s * (r - l) - t^2 / 2 = s^2 * (r - l)^2 / 2 - (t - s * (r - l))^2 / 2 := by
  ring

private theorem solvePivot (P U : Matrix X X ℝ) (C : Matrix X Z ℝ)
    (left : U * P = 1) (right : P * U = 1) (x : X → ℝ) (z : Z → ℝ) (f : X → ℝ) :
    P *ᵥ x + C *ᵥ z = f ↔ x = U *ᵥ (f - C *ᵥ z) := by
  rw [← eq_sub_iff_add_eq]
  constructor
  · intro h
    rw [← h, mulVec_mulVec, left, one_mulVec]
  · intro h
    rw [h, mulVec_mulVec, right, one_mulVec]

/-- A pivot can include constraint multipliers. Only invertibility is needed. -/
theorem eliminate (P U : Matrix X X ℝ) (C : Matrix X Z ℝ) (D : Matrix Z X ℝ)
    (H : Matrix Z Z ℝ) (left : U * P = 1) (right : P * U = 1)
    (x f : X → ℝ) (z g : Z → ℝ) :
    (P *ᵥ x + C *ᵥ z = f ∧ D *ᵥ x + H *ᵥ z = g) ↔
    (x = U *ᵥ (f - C *ᵥ z) ∧ (H - D * U * C) *ᵥ z = g - D *ᵥ U *ᵥ f) := by
  rw [solvePivot P U C left right]
  apply and_congr_right
  intro hx
  rw [hx, mulVec_sub, mulVec_sub, sub_mulVec, ← mulVec_mulVec, ← mulVec_mulVec,
    eq_sub_iff_add_eq]
  abel_nf

omit [Fintype Z] in
/-- Each orbit x + Gt meets the constraint surface once if C G has an
inverse. Any observable M annihilating the gauge is preserved. -/
theorem gauge (G : Matrix V X ℝ) (C : Matrix X V ℝ) (U : Matrix X X ℝ)
    (M : Matrix Z V ℝ) (left : U * (C * G) = 1) (right : C * G * U = 1)
    (null : M * G = 0) (x : V → ℝ) :
    ∃! y, C *ᵥ y = 0 ∧ M *ᵥ y = M *ᵥ x ∧ ∃ t, y = x + G *ᵥ t := by
  refine ⟨x + G *ᵥ U *ᵥ (-(C *ᵥ x)), ⟨?_, ?_, _, rfl⟩, ?_⟩
  · rw [mulVec_add, mulVec_mulVec, mulVec_mulVec, right, one_mulVec, add_neg_cancel]
  · rw [mulVec_add, mulVec_mulVec, null, zero_mulVec, add_zero]
  · rintro _ ⟨hy, _, t, rfl⟩
    rw [mulVec_add, mulVec_mulVec, add_eq_zero_iff_neg_eq] at hy
    rw [hy, mulVec_mulVec t U, left, one_mulVec]

/-- The full equations take coordinates and an external force. A solver
closes this system against a stiffness K and applied load b. -/
structure Level (K : Matrix V V ℝ) where
  full : (V → ℝ) → (V → ℝ) → Prop
  solve : (V → ℝ) → (V → ℝ)
  exactSolve : ∀ v b, full v (b - K *ᵥ v) ↔ v = solve b

/-- The downward pass starts at zero, irrespective of the incoming load. -/
def root (K : Matrix V V ℝ) : Level K where
  full v _ := v = 0
  solve _ := 0
  exactSolve _ _ := Iff.rfl

/-- Inductive step for any number of levels. The full relation uses only
the original coordinate maps B,A and local penalty blocks P₀,C₀,H₀.
The solve uses the stored transfer T and response J instead. -/
def join (K : Matrix V V ℝ) (B : Matrix V X ℝ) (A : Matrix V Z ℝ)
    (P₀ : Matrix X X ℝ) (C₀ : Matrix X Z ℝ) (H₀ : Matrix Z Z ℝ)
    (U : Matrix X X ℝ) (symK : Kᵀ = K) (symU : Uᵀ = U)
    (left : U * (P₀ + Bᵀ * K * B) = 1) (right : (P₀ + Bᵀ * K * B) * U = 1)
    (parent : Level (H₀ + Aᵀ * K * A - (C₀ + Bᵀ * K * A)ᵀ * U * (C₀ + Bᵀ * K * A))) :
    Level K where
  full v f := ∃ x z, v = B *ᵥ x + A *ᵥ z ∧ P₀ *ᵥ x + C₀ *ᵥ z = Bᵀ *ᵥ f ∧
    parent.full z (Aᵀ *ᵥ f - C₀ᵀ *ᵥ x - H₀ *ᵥ z)
  solve b :=
    let T := A - B * U * (C₀ + Bᵀ * K * A)
    let J := B * U * Bᵀ
    J *ᵥ b + T *ᵥ parent.solve (Tᵀ *ᵥ b)
  exactSolve v b := by
    let P := P₀ + Bᵀ * K * B
    let C := C₀ + Bᵀ * K * A
    let H := H₀ + Aᵀ * K * A
    let T := A - B * U * C
    let J := B * U * Bᵀ
    have pivot (x : X → ℝ) (z : Z → ℝ) :
        P₀ *ᵥ x + C₀ *ᵥ z = Bᵀ *ᵥ (b - K *ᵥ (B *ᵥ x + A *ᵥ z)) ↔
        P *ᵥ x + C *ᵥ z = Bᵀ *ᵥ b := by
      simp only [P, C, mulVec_sub, mulVec_add, add_mulVec, ← mulVec_mulVec,
        eq_sub_iff_add_eq]
      abel_nf
    have recover (z : Z → ℝ) :
        B *ᵥ U *ᵥ (Bᵀ *ᵥ b - C *ᵥ z) + A *ᵥ z = J *ᵥ b + T *ᵥ z := by
      simp only [J, T, sub_mulVec, mulVec_sub, ← mulVec_mulVec]
      abel_nf
    have force (z : Z → ℝ) :
        let x := U *ᵥ (Bᵀ *ᵥ b - C *ᵥ z)
        Aᵀ *ᵥ (b - K *ᵥ (B *ᵥ x + A *ᵥ z)) - C₀ᵀ *ᵥ x - H₀ *ᵥ z =
          Tᵀ *ᵥ b - (H - Cᵀ * U * C) *ᵥ z := by
      simp only [T, C, H, transpose_sub, transpose_add, transpose_mul, transpose_transpose,
        symU, symK, sub_mulVec, add_mulVec, mulVec_add, mulVec_sub, ← mulVec_mulVec]
      abel_nf
    have localSolve := solvePivot P U C left right
    constructor
    · rintro ⟨x, z, rfl, hx, hz⟩
      rw [pivot, localSolve] at hx
      subst x
      rw [force, parent.exactSolve] at hz
      rw [recover, hz]
    · intro hv
      let z := parent.solve (Tᵀ *ᵥ b)
      refine ⟨U *ᵥ (Bᵀ *ᵥ b - C *ᵥ z), z, ?_, ?_⟩
      · rw [recover]
        exact hv
      · rw [hv, ← show B *ᵥ U *ᵥ (Bᵀ *ᵥ b - C *ᵥ z) + A *ᵥ z =
            J *ᵥ b + T *ᵥ z from recover z, pivot, localSolve, force, parent.exactSolve]
        exact ⟨rfl, rfl⟩
end
end TomoJAX.Alignment
