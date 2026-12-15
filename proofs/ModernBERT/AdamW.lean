module
public import Mathlib.Analysis.Real.Sqrt

/-! One embedding column at a time. Rows share the same step schedule. -/
public noncomputable section
namespace ModernBERT.AdamW

structure State where
  weight : ℝ
  mean : ℝ
  variance : ℝ

structure Schedule where
  factor : ℝ  -- 1 - learning rate * weight decay
  correction : ℝ
  scale : ℝ

def step (x : State) (s : Schedule) (g : ℝ) : State :=
  let m := 0.9 * x.mean + 0.1 * g
  let v := 0.999 * x.variance + 0.001 * g ^ 2
  ⟨x.weight * s.factor - s.correction * m / (Real.sqrt v * s.scale + 1e-8), m, v⟩

/-- The merge kernel reads only the recorded schedule for an idle row. -/
def replay (x : State) (s : Schedule) : State :=
  let m := 0.9 * x.mean
  let v := 0.999 * x.variance
  ⟨x.weight * s.factor - s.correction * m / (Real.sqrt v * s.scale + 1e-8), m, v⟩

theorem replay_eq (x : State) (s : Schedule) : replay x s = step x s 0 := by
  simp [step, replay]

variable {Row : Type}

structure Batch (Row : Type) where
  schedule : Schedule
  grad : Row → ℝ

/-- Update a table indexed by all rows or by a compact subset of rows. -/
def run {Index : Type} (row : Index → Row) (table : Index → State)
    (bs : List (Batch Row)) : Index → State :=
  bs.foldl (fun t b i => step (t i) b.schedule (b.grad (row i))) table

def window (active : Row → Prop) [DecidablePred active] (table : Row → State)
    (bs : List (Batch Row)) (i : Row) : State :=
  if h : active i then
    run Subtype.val (fun r : Subtype active => table r.val) bs ⟨i, h⟩
  else
    (bs.map Batch.schedule).foldl replay (table i)

private theorem run_row {Index : Type} (row : Index → Row) (table : Index → State)
    (bs : List (Batch Row)) (i : Index) :
    run row table bs i =
      bs.foldl (fun x b => step x b.schedule (b.grad (row i))) (table i) := by
  induction bs generalizing table with
  | nil => rfl
  | cons b bs ih => exact ih (fun j => step (table j) b.schedule (b.grad (row j)))

/-- Equality of every weight and both moments at the window boundary. -/
theorem window_eq_dense (active : Row → Prop) [DecidablePred active]
    (table : Row → State) (bs : List (Batch Row))
    (idle : ∀ i, ¬active i → ∀ b ∈ bs, b.grad i = 0) :
    window active table bs = run id table bs := by
  funext i
  rw [run_row]
  unfold window
  split
  · rw [run_row]
    rfl
  · rename_i h
    have zeros := idle i h
    clear idle
    generalize table i = x
    induction bs generalizing x with
    | nil => rfl
    | cons b bs ih =>
      simp only [List.map_cons, List.foldl_cons, id_eq, zeros b List.mem_cons_self, replay_eq]
      exact ih (fun c hc => zeros c (List.mem_cons_of_mem _ hc)) _

end ModernBERT.AdamW
