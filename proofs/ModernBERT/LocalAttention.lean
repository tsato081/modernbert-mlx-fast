module
public import Mathlib.Analysis.Complex.Exponential

/-! One head with n + 1 positions and d features. Q is already scaled by 1/8. -/
public noncomputable section
open scoped Classical
namespace ModernBERT.LocalAttention

abbrev Pos (n : ℕ) := Fin (n + 1)
abbrev Matrix (n d : ℕ) := Pos n → Fin d → ℝ
abbrev Scores (n : ℕ) := Pos n → Pos n → ℝ
abbrev Mask (n : ℕ) := Pos n → Pos n → Prop

variable {n d : ℕ}

def valid (key : Pos n → Prop) (i j : Pos n) : Prop :=
  key j ∧ i.val ≤ j.val + 64 ∧ j.val ≤ i.val + 64

def band (i j : Pos n) : Prop :=
  i.val / 64 ≤ j.val / 64 + 1 ∧ j.val / 64 ≤ i.val / 64 + 1

def narrow (i j : Pos n) : Prop :=
  let start := (i.val - 64) / 128 * 128
  start ≤ j.val ∧ j.val < start + 256

variable (key : Pos n → Prop)

theorem coverage (i j : Pos n) (h : valid key i j) : band i j ∧ narrow i j := by
  unfold valid at h
  unfold band narrow
  dsimp
  omega

def keep (mask : Mask n) (x : Scores n) : Scores n :=
  fun i j => if mask i j then x i j else 0

def dot (x y : Matrix n d) : Scores n := fun i j => ∑ a, x i a * y j a

def mul (x : Scores n) (y : Matrix n d) : Matrix n d := fun i a => ∑ j, x i j * y j a

def tr (x : Scores n) : Scores n := fun i j => x j i

def softmax (mask : Mask n) (s : Scores n) : Scores n := fun i j =>
  let w := keep mask (fun r c => Real.exp (s r c))
  if ∃ k, mask i k then w i j / (∑ k, w i k) else 1 / (↑n + 1 : ℝ)

/-- Rebase any partial denominator from its local peak to a common peak.
An empty group contributes the empty sum. -/
theorem rebase (keys : Finset (Pos n)) (s : Pos n → ℝ) (peak hi : ℝ) :
    (∑ j ∈ keys, Real.exp (s j - peak)) * Real.exp (peak - hi) =
      ∑ j ∈ keys, Real.exp (s j - hi) := by
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j _
  rw [← Real.exp_add, sub_add_sub_cancel]

/-- Subtracting a common row maximum preserves normalized probabilities. -/
theorem shift_eq (mask : Mask n) (s : Scores n) (hi : Pos n → ℝ) :
    softmax mask (fun i j => s i j - hi i) = softmax mask s := by
  funext i j
  let w := keep mask (fun r c => Real.exp (s r c))
  have scaled (k : Pos n) :
      keep mask (fun r c => Real.exp (s r c - hi r)) i k = w i k / Real.exp (hi i) := by
    by_cases h : mask i k <;> simp [keep, w, h, Real.exp_sub]
  have total : (∑ k, w i k / Real.exp (hi i)) = (∑ k, w i k) / Real.exp (hi i) := by
    simp only [div_eq_mul_inv, Finset.sum_mul]
  simp only [softmax, scaled, total, div_div_div_cancel_right₀ (Real.exp_ne_zero (hi i))]
  rfl

def fastProb (s : Scores n) : Scores n :=
  softmax (fun i j => valid key i j ∧ narrow i j) (keep band s)

theorem prob_eq (s : Scores n) : fastProb key s = softmax (valid key) s := by
  have masks : (fun i j => valid key i j ∧ narrow i j) = valid key := by
    funext i j
    exact propext ⟨And.left, fun h => ⟨h, (coverage key i j h).2⟩⟩
  have weights : keep (valid key) (fun i j => Real.exp (keep band s i j)) =
      keep (valid key) (fun i j => Real.exp (s i j)) := by
    funext i j
    by_cases h : valid key i j
    · simp [keep, h, (coverage key i j h).1]
    · simp [keep, h]
  unfold fastProb
  rw [masks]
  unfold softmax
  rw [weights]

/-- One row with mass at both endpoints opens the whole 64-row block. -/
def blocks (p : Scores n) (i j : Pos n) : Prop :=
  band i j ∨ ∃ r : Pos n, r.val / 64 = i.val / 64 ∧ p r 0 ≠ 0 ∧ p r (Fin.last n) ≠ 0

theorem values_eq (s : Scores n) :
    let p := softmax (valid key) s
    keep (blocks p) p = p := by
  intro p
  funext i j
  by_cases h : ∃ k, valid key i k
  · by_cases v : valid key i j
    · exact ite_eq_left (Or.inl (coverage key i j v).1 : blocks p i j)
    · have z : p i j = 0 := by simp [p, softmax, h, keep, v]
      simp [keep, z]
  · have nz (k : Pos n) : p i k ≠ 0 := by
      simp only [p, softmax, ite_eq_right h]
      positivity
    exact ite_eq_left (Or.inr ⟨i, rfl, nz _, nz _⟩ : blocks p i j)

theorem forward_eq (q k v : Matrix n d) :
    let p := fastProb key (dot q k)
    mul (keep (blocks p) p) v = mul (softmax (valid key) (dot q k)) v := by
  dsimp only
  rw [prob_eq, values_eq]

/-- Dense softmax VJP. Masked logits are constants. -/
def denseDS (p dp : Scores n) : Scores n :=
  keep (valid key) fun i j => p i j * (dp i j - ∑ r, p i r * dp i r)

/-- Restrict dP to value blocks and the reduction to two aligned chunks. -/
def fastDS (p dp : Scores n) : Scores n :=
  let w := keep narrow (fun i j => p i j * keep (blocks p) dp i j)
  keep band (keep (valid key) fun i j => w i j - p i j * ∑ r, w i r)

theorem score_grad_eq (s dp : Scores n) :
    fastDS key (softmax (valid key) s) dp = denseDS key (softmax (valid key) s) dp := by
  let p := softmax (valid key) s
  change fastDS key p dp = denseDS key p dp
  funext i j
  by_cases h : valid key i j
  · have weighted (r : Pos n) :
        keep narrow (fun a b => p a b * keep (blocks p) dp a b) i r = p i r * dp i r := by
      by_cases v : valid key i r
      · have b : blocks p i r := Or.inl (coverage key i r v).1
        simp [keep, b, (coverage key i r v).2]
      · have someKey : ∃ k, valid key i k := ⟨j, h⟩
        have z : p i r = 0 := by simp [p, softmax, someKey, keep, v]
        simp [keep, z]
    unfold fastDS denseDS
    rw [show ∀ x : Scores n, keep band x i j = x i j from
          fun _ => ite_eq_left (coverage key i j h).1]
    simp only [show ∀ x : Scores n, keep (valid key) x i j = x i j from
          fun _ => ite_eq_left h, weighted, mul_sub]
  · simp [fastDS, denseDS, keep, h]

/-- Return the gradients for scaled Q, K and V, given any output cotangent. -/
def denseBackward (q k v g : Matrix n d) :=
  let p := softmax (valid key) (dot q k)
  let ds := denseDS key p (dot g v)
  (mul ds k, mul (tr ds) q, mul (tr p) g)

def fastBackward (q k v g : Matrix n d) :=
  let p := fastProb key (dot q k)
  let ds := fastDS key p (dot g v)
  (mul ds k, mul (tr ds) q, mul (tr (keep (blocks p) p)) g)

theorem backward_eq (q k v g : Matrix n d) :
    fastBackward key q k v g = denseBackward key q k v g := by
  unfold fastBackward denseBackward
  rw [prob_eq]
  dsimp only
  rw [score_grad_eq, values_eq]

end ModernBERT.LocalAttention
