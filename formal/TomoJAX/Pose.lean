import TomoJAX.Projector
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-! Directional derivatives along a differentiable one-parameter pose curve.
The marching axis is fixed. Samples outside the grid still read zero. -/
namespace TomoJAX.Pose
open Projector Finset Filter
open scoped Topology
noncomputable section

def slope (cubic : Bool) (t : ℝ) (i : ℤ) : ℝ :=
  if cubic then
    if i = -1 then -1/2 + t * (2 - 3/2*t)
    else if i = 0 then t * (9/2*t - 5)
    else if i = 1 then 1/2 + t * (4 - 9/2*t)
    else if i = 2 then t * (3/2*t - 1)
    else 0
  else if i = 0 then -1 else if i = 1 then 1 else 0

variable {t : ℝ}

theorem tapD {q : ℝ → ℝ} {d : ℝ} (h : HasDerivAt q d t) (c : Bool) (i : ℤ) :
    HasDerivAt (fun s => tap c (q s) i) (slope c (q t) i * d) t := by
  have one := h.const_sub (1 : ℝ)
  have lin := h.const_mul (3/2 : ℝ)
  cases c
  · by_cases a : i = 0
    · simpa [tap, slope, a] using one
    by_cases b : i = 1
    · simpa [tap, slope, b] using h
    simpa [tap, slope, a, b] using hasDerivAt_const t (0 : ℝ)
  by_cases a : i = -1
  · simp only [tap, slope, a, ↓reduceIte]
    convert (h.const_mul (-(1/2) : ℝ)).fun_mul (one.fun_pow 2) using 1
    ring
  by_cases b : i = 0
  · simp only [tap, slope, b, ↓reduceIte, show (0 : ℤ) ≠ -1 by decide]
    convert ((h.fun_pow 2).fun_mul (lin.sub_const (5/2))).const_add 1 using 1
    ring
  by_cases e : i = 1
  · simp only [tap, slope, e, ↓reduceIte, show (1 : ℤ) ≠ -1 by decide,
      show (1 : ℤ) ≠ 0 by decide]
    convert h.fun_mul ((h.fun_mul (lin.const_sub 2)).const_add (1/2)) using 1
    ring
  by_cases f : i = 2
  · simp only [tap, slope, f, ↓reduceIte, show (2 : ℤ) ≠ -1 by decide,
      show (2 : ℤ) ≠ 0 by decide, show (2 : ℤ) ≠ 1 by decide]
    convert ((h.fun_pow 2).const_mul (-(1/2) : ℝ)).fun_mul one using 1
    ring
  simpa [tap, slope, a, b, e, f] using hasDerivAt_const t (0 : ℝ)

/-- Adjacent cells share a voxel at offset 1 from the left and 0
from the right. Zero values here also describe padding at a grid face. -/
theorem knot (l x r : ℝ) :
    l * slope false 1 0 + x * slope false 1 1 = x-l ∧
    x * slope false 0 0 + r * slope false 0 1 = r-x ∧
    l * slope true 1 0 + x * slope true 1 1 + r * slope true 1 2 = (r-l)/2 ∧
    l * slope true 0 (-1) + x * slope true 0 0 + r * slope true 0 1 = (r-l)/2 ∧
    slope true 1 (-1) = 0 ∧ slope true 0 2 = 0 := by
  norm_num [slope]
  all_goals repeat' constructor
  all_goals ring

/-- The physical length squared of an index-space direction, including
the anisotropic change of units. -/
theorem squared {I : Type} [Fintype I] (v : I → ℝ → ℝ) (dv spacing : I → ℝ)
    (h : ∀ i, HasDerivAt (v i) (dv i) t) :
    HasDerivAt (fun s => ∑ i, (spacing i * v i s)^2)
      (∑ i, 2 * spacing i^2 * v i t * dv i) t := by
  refine HasDerivAt.fun_sum fun i _ => ?_
  convert ((h i).const_mul (spacing i)).fun_pow 2 using 1
  ring

/-- Intersection with plane k for origin (a,b) and direction (u,v). -/
theorem crossing {a b u v : ℝ → ℝ} {da db du dv : ℝ} (k : ℝ)
    (ha : HasDerivAt a da t) (hb : HasDerivAt b db t)
    (hu : HasDerivAt u du t) (hv : HasDerivAt v dv t) (nz : u t ≠ 0) :
    let l := (k - a t) / u t
    HasDerivAt (fun s => b s + (k - a s) / u s * v s)
      (db + l * dv - (da + l * du) / u t * v t) t := by
  intro l
  convert hb.fun_add (((ha.const_sub k).fun_div hu nz).fun_mul hv) using 1
  unfold l
  field_simp
  ring

/-- Squared physical ray length n is one for unit parallel rays.
s is the constant sign of the selected component on this neighborhood. -/
theorem path {n a : ℝ → ℝ} {dn da s : ℝ}
    (hn : HasDerivAt n dn t) (ha : HasDerivAt a da t)
    (pos : 0 < n t) (nz : a t ≠ 0) (hs : ∀ᶠ u in 𝓝 t, |a u| = s * a u) :
    HasDerivAt (fun u => Real.sqrt (n u) / |a u|)
      (dn / (2 * Real.sqrt (n t)) / |a t| - Real.sqrt (n t) * (s * da) / |a t|^2) t := by
  have h : HasDerivAt (fun u => |a u|) (s * da) t :=
    (ha.const_mul s).congr_of_eventuallyEq hs
  have ne := abs_ne_zero.mpr nz
  convert (hn.sqrt pos.ne').fun_div h ne using 1
  field_simp

private theorem fixed {q : ℝ → ℝ} {d : ℝ} (h : HasDerivAt q d t)
    (lo : (⌊q t⌋ : ℝ) < q t) : ∀ᶠ s in 𝓝 t, ⌊q s⌋ = ⌊q t⌋ := by
  have l := continuousAt_const.eventually_lt h.continuousAt lo
  have u := h.continuousAt.eventually_lt continuousAt_const (Int.lt_floor_add_one (q t))
  filter_upwards [l, u] with s h₁ h₂ using Int.floor_eq_iff.mpr ⟨le_of_lt h₁, h₂⟩

variable {V K : Type} [Fintype V] [Fintype K] [DecidableEq K]

def column (c : Bool) (x : V → ℝ) (r : Ray V K) (db dc : K → ℝ) (dp : ℝ) :=
  ∑ k, ∑ i ∈ taps, ∑ j ∈ taps,
    let b := r.qb k - ⌊r.qb k⌋
    let e := r.qc k - ⌊r.qc k⌋
    sample r x k i j *
      ((slope c b i * db k * tap c e j + tap c b i * slope c e j * dc k) * r.path +
        tap c b i * tap c e j * dp)

theorem jacobian (c : Bool) (x : V → ℝ) (r : Ray V K)
    (b e : K → ℝ → ℝ) (p : ℝ → ℝ) (db de : K → ℝ) (dp : ℝ)
    (hb : ∀ k, HasDerivAt (b k) (db k) t) (he : ∀ k, HasDerivAt (e k) (de k) t)
    (hp : HasDerivAt p dp t)
    (ib : ∀ k, (⌊b k t⌋ : ℝ) < b k t) (ie : ∀ k, (⌊e k t⌋ : ℝ) < e k t) :
    let ray := fun s => {r with qb := fun k => b k s, qc := fun k => e k s, path := p s}
    HasDerivAt (fun s => forward c x (ray s)) (column c x (ray t) db de dp) t := by
  intro ray
  unfold forward column
  refine HasDerivAt.fun_sum fun k _ => HasDerivAt.fun_sum fun i _ =>
    HasDerivAt.fun_sum fun j _ => ?_
  have h := ((((tapD ((hb k).sub_const (⌊b k t⌋ : ℝ)) c i).fun_mul
    (tapD ((he k).sub_const (⌊e k t⌋ : ℝ)) c j)).fun_mul hp).const_mul
      (sample (ray t) x k i j))
  apply HasDerivAt.congr_of_eventuallyEq (f := fun s => sample (ray t) x k i j *
    (tap c (b k s - ⌊b k t⌋) i * tap c (e k s - ⌊e k t⌋) j * p s))
  · convert h using 1
    simp only [ray]
    ring
  filter_upwards [fixed (hb k) (ib k), fixed (he k) (ie k)] with s h₁ h₂
  simp only [sample, ray, h₁, h₂]
  ring

end
end TomoJAX.Pose
