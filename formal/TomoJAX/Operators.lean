import TomoJAX.Steps

/-! Exact finite sums. Indices may be empty unless a denominator is required. -/
namespace TomoJAX.Operators
open Finset
noncomputable section

variable {V D I : Type} [Fintype V] [Fintype D] [Fintype I]

/-- Mask the last edge of each line before taking either difference.
For a singleton both the incoming and outgoing edges are masked. -/
def flux (edge : V → Bool) (p : V → ℝ) (i : V) := if edge i then p i else 0

def grad (next : Equiv.Perm V) (edge : V → Bool) (c : ℝ) (u : V → ℝ) (i : V) :=
  if edge i then c * (u (next i) - u i) else 0

def divergence (next : Equiv.Perm V) (edge : V → Bool) (c : ℝ) (p : V → ℝ) (i : V) :=
  c * (flux edge p i - flux edge p (next.symm i))

theorem tvAdjoint (next : D → Equiv.Perm V) (edge : D → V → Bool) (c : D → ℝ)
    (u : V → ℝ) (p : D → V → ℝ) :
    (∑ d, ∑ i, grad (next d) (edge d) (c d) u i * p d i) =
      -(∑ i, u i * ∑ d, divergence (next d) (edge d) (c d) (p d) i) := by
  simp only [mul_sum]
  rw [sum_comm (s := (univ : Finset V)), ← sum_neg_distrib]
  apply sum_congr rfl
  intro d _
  have reindex := Equiv.sum_comp (next d)
    (fun i => u i * c d * flux (edge d) (p d) ((next d).symm i))
  simp only [Equiv.symm_apply_apply] at reindex
  unfold divergence
  simp only [← mul_assoc, mul_sub, sum_sub_distrib]
  rw [← reindex, neg_sub, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  cases h : edge d i <;> simp [grad, flux, h]; ring

def dot (a b : I → ℝ) := ∑ i, a i * b i

def project (A : I → V → ℝ) (x : V → ℝ) (i : I) := dot (A i) x

def normal (A : I → V → ℝ) (r : I → ℝ) (j : V) := ∑ i, r i * A i j

theorem matched (A : I → V → ℝ) (r : I → ℝ) (p : V → ℝ) :
    dot r (project A p) = dot (normal A r) p := by
  unfold project normal dot
  simp only [mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

/-- For the first direction take p = Aᵀr. The second conjunct supplies
the hypothesis of the next step for any beta, including gamma'/gamma. -/
theorem cgls (A : I → V → ℝ) (r : I → ℝ) (p : V → ℝ) (β : ℝ)
    (conjugate : dot (normal A r) p = dot (normal A r) (normal A r))
    (ok : 0 < dot (project A p) (project A p)) :
    let γ := dot (normal A r) (normal A r)
    let q := project A p
    let α := γ / dot q q
    let s := fun i => r i - α * q i
    dot s s ≤ dot r r ∧
      dot (normal A s) (fun j => normal A s j + β * p j) = dot (normal A s) (normal A s) := by
  intro γ q α s
  have hp : dot r q = γ := (matched A r p).trans conjugate
  have ha : α * dot q q = γ := div_mul_cancel₀ _ ok.ne'
  have orth : dot (normal A s) p = 0 := by
    rw [← matched]
    change dot s q = 0
    have eq : dot s q = dot r q - α * dot q q := by
      simp only [s, dot, sub_mul, sum_sub_distrib, mul_sum, mul_assoc]
    rw [eq, hp, ha, sub_self]
  constructor
  · have eq : dot s s = dot r r - 2*α*dot r q + α^2*dot q q := by
      simp only [dot, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by unfold s; ring
    rw [eq, hp, sq α, mul_assoc α α, ha]
    have hn : 0 ≤ γ := sum_nonneg fun j _ => mul_self_nonneg _
    nlinarith only [mul_nonneg (div_nonneg hn ok.le) hn, show α = γ / dot q q by rfl]
  · have eq : dot (normal A s) (fun j => normal A s j + β * p j) =
        dot (normal A s) (normal A s) + β * dot (normal A s) p := by
      simp only [dot, mul_add, sum_add_distrib, mul_sum]
      congr 1
      exact sum_congr rfl fun j _ => by ring
    rw [eq, orth, mul_zero, add_zero]

/-- A view owns all its detector entries. Each scalar can be a loss,
a gradient component or a sensitivity. Normalize after reduction. -/
def reduce [DecidableEq D] (owner : I → D) (weight f : I → ℝ) (scale penalty : ℝ) :=
  scale * (∑ d, ∑ i ∈ univ with owner i = d, weight i * f i) + penalty

omit [Fintype V] in
theorem shards [DecidableEq D] (owner : I → D) (weight residual : I → ℝ)
    (J : I → V → ℝ) (scale reg : ℝ) (regD : V → ℝ) :
    reduce owner weight (fun i => (residual i)^2 / 2) scale reg =
      scale * (∑ i, weight i * ((residual i)^2 / 2)) + reg ∧
    ∀ j, reduce owner weight (fun i => residual i * J i j) scale (regD j) =
      scale * (∑ i, weight i * (residual i * J i j)) + regD j := by
  simp [reduce, sum_fiberwise]

end
end TomoJAX.Operators
