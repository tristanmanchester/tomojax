import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import TomoJAX.Bounds
import TomoJAX.Slabs
import Mathlib.Tactic.FieldSimp

namespace TomoJAX.Coverage
open Finset Slabs
noncomputable section

/-- Componentwise backward error for either row of a stored inverse.
p is that pixel, l is the other pixel. Swap the columns for the second row.
eb,ec include product and addition errors, with the same rounded hb,hc
on both sides. No exact inverse or diagonal structure is required. -/
theorem inverse {ib ic u v w z b c hb hc p l eb ec : ℝ}
    (qb : b = u*p + v*l + hb + eb) (qc : c = w*p + z*l + hc + ec) :
    |p - (ib * (b - hb) + ic * (c - hc))| ≤
      |1 - (ib*u + ic*w)| * |p| + |ib*v + ic*z| * |l| +
        |ib| * |eb| + |ic| * |ec| := by
  rw [← abs_mul, ← abs_mul, ← abs_mul, ← abs_mul, qb, qc]
  have h : p - (ib * (u*p + v*l + hb + eb - hb) + ic * (w*p + z*l + hc + ec - hc)) =
      (1 - (ib*u + ic*w))*p - (ib*v + ic*z)*l - ib*eb - ic*ec := by ring
  rw [h]
  exact (abs_sub ..).trans (add_le_add_right
    ((abs_sub ..).trans (add_le_add_right (abs_sub ..) _)) _)

/-- Consume center rounding and final expansion errors out of the padding
before applying Bounds.contains to the actual floor and ceil. -/
theorem rounded (a : Bounds.Axis) {b c qb qc hb hc r cu δ width lo hi : ℝ}
    (det : 0 ≤ a.pixel ∧ a.pixel < a.count)
    (nonzero : 0 < |a.ib| + |a.ic|)
    (support : |qb - b| < r ∧ |qc - c| < r)
    (center : |cu - (a.ib * (b-hb) + a.ic * (c-hc))| ≤ δ)
    (residual : |a.pixel - (a.ib * (qb-hb) + a.ic * (qc-hc))| ≤ a.pad)
    (widthDef : width = (|a.ib| + |a.ic|) * r)
    (left : lo ≤ cu - δ - width - a.pad) (right : cu + δ + width + a.pad ≤ hi) :
    max (⌊lo⌋ + 1) 0 ≤ a.pixel ∧ a.pixel < min ⌈hi⌉ a.count := by
  subst width
  let axis := {a with lo := cu - δ, hi := cu + δ}
  have valid : axis.valid b c qb qc hb hc := by
    obtain ⟨hl, hh⟩ := abs_le.mp center
    exact ⟨det.1, det.2, nonzero, by dsimp [axis]; linarith,
      by dsimp [axis]; linarith, residual⟩
  have hh := Bounds.contains axis valid support.1 support.2
  exact ⟨le_trans (max_le_max (add_le_add_right (Int.floor_mono left) 1) le_rfl) hh.1,
    lt_of_lt_of_le hh.2 (min_le_min (Int.ceil_mono right) le_rfl)⟩

/-- Cross-multiplied discrepancy. The reference line has n₀ = pixel*d₀.
For affine forms, en and ed can be obtained from absolute coefficient
times displacement bounds, without dividing by the perturbed depth. -/
theorem ratio {n d n₀ d₀ p en ed budget : ℝ}
    (pos : 0 < d) (ray : n₀ = p * d₀)
    (hn : |n - n₀| ≤ en) (hd : |d - d₀| ≤ ed)
    (ok : en + |p| * ed ≤ budget * d) : |p - n / d| ≤ budget := by
  rw [← mul_div_cancel_right₀ p pos.ne', ← sub_div, abs_div, abs_of_pos pos, div_le_iff₀ pos]
  have h : p*d - n = p*(d-d₀) - (n-n₀) := by rw [ray]; ring
  rw [h]
  apply (abs_sub ..).trans
  rw [abs_mul, add_comm]
  exact (add_le_add hn (mul_le_mul_of_nonneg_left hd (abs_nonneg _))).trans ok

/-- Each support intersection has its own depth. Only the visible branch
requires a projection error budget; a source-plane crossing uses every row. -/
theorem row (n d : Affine) {lo hi x y z : ℝ} {nv pixel : ℤ} (behind : Bool)
    (det : 0 ≤ pixel ∧ pixel < nv)
    (corners : behind = false → ∀ i j k, corner i → corner j → corner k →
      within lo hi (n.eval i j k) (d.eval i j k))
    (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1) (hz : 0 ≤ z ∧ z ≤ 1)
    (bounds : behind = false → ∃ n₀ d₀ en ed : ℝ, n₀ = pixel*d₀ ∧
      |n.eval x y z - n₀| ≤ en ∧ |d.eval x y z - d₀| ≤ ed ∧
      en + |(pixel : ℝ)| * ed ≤ d.eval x y z) :
    (window nv lo hi behind).1 ≤ pixel ∧ pixel < (window nv lo hi behind).2 := by
  apply covers n d behind det corners hx hy hz
  intro h
  obtain ⟨_, _, _, _, line, hn, hd, ok⟩ := bounds h
  exact ratio (box n d (corners h) hx hy hz).1 line hn hd (by simpa using ok)

/-- The box is enlarged by one interpolation tap before applying this
lemma. e bounds inverse corner errors and f the forward discrepancy.
Crossing the source plane bypasses this pruning test entirely. -/
theorem footprint (n d : Affine) {lo hi x y z e f : ℝ} {pixel : ℤ}
    (corners : ∀ i j k, corner i → corner j → corner k →
      within (lo-e) (hi+e) (n.eval i j k) (d.eval i j k))
    (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1) (hz : 0 ≤ z ∧ z ≤ 1)
    (margin : e + f < 1)
    (ray : |pixel - n.eval x y z / d.eval x y z| ≤ f) :
    ⌊lo⌋ ≤ pixel ∧ pixel ≤ ⌈hi⌉ := by
  obtain ⟨pos, low, high⟩ := box n d corners hx hy hz
  obtain ⟨under, over⟩ := abs_le.mp ray
  have l : (⌊lo⌋ : ℝ) < pixel + 1 := by
    linarith [Int.floor_le lo, (le_div_iff₀ pos).mpr low]
  have h : (pixel : ℝ) < ⌈hi⌉ + 1 := by
    linarith [Int.le_ceil hi, (div_le_iff₀ pos).mpr high]
  have hl : ⌊lo⌋ < pixel + 1 := by exact_mod_cast l
  have hh : pixel < ⌈hi⌉ + 1 := by exact_mod_cast h
  omega

/-- A point on a stored ray perturbed by displacement v. n and d have
affine coefficient vectors a and b. δ bounds displacement by coordinate,
and η permits mismatch of the reference ray with the plane calibration. -/
theorem displaced {I : Type} [Fintype I] (a b v δ : I → ℝ)
    {n d n₀ d₀ p η budget : ℝ}
    (hn : n = n₀ + ∑ i, a i * v i) (hd : d = d₀ + ∑ i, b i * v i)
    (ref : |n₀ - p*d₀| ≤ η) (pos : 0 < d) (err : ∀ i, |v i| ≤ δ i)
    (ok : η + ∑ i, |a i - p*b i| * δ i ≤ budget * d) :
    |p - n / d| ≤ budget := by
  rw [← mul_div_cancel_right₀ p pos.ne', ← sub_div, abs_div, abs_of_pos pos, div_le_iff₀ pos,
    abs_sub_comm]
  have h : n - p*d = (n₀ - p*d₀) + ∑ i, (a i - p*b i)*v i := by
    simp only [hn, hd, mul_add, mul_sum, sub_mul, sum_sub_distrib, mul_assoc]
    ring
  rw [h]
  refine (abs_add_le ..).trans ((add_le_add ref ?_).trans ok)
  apply (abs_sum_le_sum_abs ..).trans
  apply sum_le_sum
  intro i _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (err i) (abs_nonneg _)

/-- A nonzero matrix entry has a contributing crossing in the expanded
slab. Bounds lo,hi are shared by all rays of that slab. -/
def reaches (lo hi : ℝ) (behind : Bool) (pixel : ℤ) : Prop :=
  behind = false → ∃ (n d : Affine) (x y z n₀ d₀ en ed : ℝ),
    (∀ i j k, corner i → corner j → corner k → within lo hi (n.eval i j k) (d.eval i j k)) ∧
    (0 ≤ x ∧ x ≤ 1) ∧ (0 ≤ y ∧ y ≤ 1) ∧ (0 ≤ z ∧ z ≤ 1) ∧
    n₀ = pixel*d₀ ∧ |n.eval x y z - n₀| ≤ en ∧ |d.eval x y z - d₀| ≤ ed ∧
    en + |(pixel : ℝ)| * ed ≤ d.eval x y z

theorem member {lo hi : ℝ} {behind : Bool} {nv pixel : ℤ}
    (det : 0 ≤ pixel ∧ pixel < nv) (hit : reaches lo hi behind pixel) :
    (window nv lo hi behind).1 ≤ pixel ∧ pixel < (window nv lo hi behind).2 := by
  cases behind
  · obtain ⟨n,d,x,y,z,n₀,d₀,en,ed,cs,hx,hy,hz,h⟩ := hit rfl
    exact row n d false det (fun _ => cs) hx hy hz (fun _ => ⟨n₀,d₀,en,ed,h⟩)
  · exact det

variable {S V R : Type} [Fintype S] [DecidableEq S] [Fintype V] [Fintype R] [DecidableEq R]

/-- A voxel belongs to exactly one slab, including a partial final slab.
Rows can be in many windows. Widening a window preserves the hypothesis. -/
theorem assemble (owner : V → S) (visits : S → Finset R) (A : R → V → ℝ)
    (nv : ℤ) (pixel : R → ℤ) (lo hi : S → ℝ) (behind : S → Bool) (order : Equiv.Perm S)
    (det : ∀ i, 0 ≤ pixel i ∧ pixel i < nv)
    (support : ∀ i j, A i j ≠ 0 → reaches (lo (owner j)) (hi (owner j))
      (behind (owner j)) (pixel i))
    (schedule : ∀ s i, let w := window nv (lo s) (hi s) (behind s)
      w.1 ≤ pixel i ∧ pixel i < w.2 → i ∈ visits s)
    (x : V → ℝ) (y : R → ℝ) :
    (∀ i, (∑ s, ∑ j ∈ univ with owner j = order s,
      if i ∈ visits (order s) then A i j * x j else 0) = ∑ j, A i j * x j) ∧
    (∀ j, (∑ i ∈ visits (owner j), A i j * y i) = ∑ i, A i j * y i) := by
  have cover (i : R) (j : V) (ne : A i j ≠ 0) : i ∈ visits (owner j) :=
    schedule (owner j) i (member (det i) (support i j ne))
  constructor
  · intro i
    rw [Equiv.sum_comp order (fun s => ∑ j ∈ univ with owner j = s,
      if i ∈ visits s then A i j * x j else 0)]
    rw [← sum_fiberwise univ owner (fun j => A i j * x j)]
    apply sum_congr rfl
    intro s _
    apply sum_congr rfl
    intro j hj
    rw [← (mem_filter.mp hj).2]
    by_cases h : A i j = 0
    · simp [h]
    simp [cover i j h]
  · intro j
    apply sum_subset (subset_univ _)
    intro i _ h
    exact mul_eq_zero_of_left (Classical.byContradiction fun hn => h (cover i j hn)) _

end
end TomoJAX.Coverage
