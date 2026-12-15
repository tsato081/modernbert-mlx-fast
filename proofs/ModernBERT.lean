module
public import ModernBERT.AdamW
public import ModernBERT.LocalAttention

-- Check the transitive dependencies of the public results on every build.
run_cmd do
  for result in [``ModernBERT.AdamW.window_eq_dense,
                 ``ModernBERT.LocalAttention.rebase,
                 ``ModernBERT.LocalAttention.shift_eq,
                 ``ModernBERT.LocalAttention.forward_eq,
                 ``ModernBERT.LocalAttention.backward_eq] do
    for ax in ← Lean.collectAxioms result do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "{result} depends on unexpected axiom {ax}"
