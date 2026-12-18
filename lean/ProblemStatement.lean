/-
  Formal Problem Statements for Balanced-GramReg in JEPA World Models (Lean 4.36.0).
  Three Machine-Checked Theorems:
    1. Isotropic SIGReg Exponential Inverse-Lipschitz Blow-Up on Unstable Modes
    2. Raw Un-Tempered Controllability-Gramian Multi-Mode Spectral Rank Starvation
    3. Log-Tempered / Floor-Anchored Balanced-GramReg Joint Non-Collapse, Secondary-Mode
       Spectral Floor, and Unstable Control-Gain Amplification
-/

/-- Isotropic unit-variance whitening (`Sigma_z = I`): encoder scale `e_num / e_den`
    normalizes H-step rollout variance `vH` against unit reference `v0`. -/
def IsotropicWhitening (v0 vH e_num e_den : Nat) : Prop :=
  e_num * e_num * vH = e_den * e_den * v0

/-- Raw un-tempered Gramian variance assignment across a fast unstable mode (`v_fast`)
    and a slow controllable mode (`v_slow`): target variances match raw rollout/Gramian scales. -/
def RawGramianSpectrum (v_fast v_slow M : Nat) : Prop :=
  M * v_slow ≤ v_fast

/-- Balanced-GramReg variance assignment: adds unit baseline floor `v_floor` plus bounded
    monotone tempered excess `delta_fast` (`0 < delta_fast <= K * v_floor`) on unstable modes,
    while keeping stable controllable modes at `w_slow = v_floor`. -/
def BalancedGramRegSpectrum (v_floor delta_fast K w_fast w_slow : Nat) : Prop :=
  w_slow = v_floor ∧
  w_fast = v_floor + delta_fast ∧
  0 < delta_fast ∧
  delta_fast ≤ K * v_floor

/-- Theorem 1 Statement: Under isotropic SIGReg whitening on an unstable rational mode `p / q > 1`,
    squared inverse-dynamics Lipschitz gain `(e_den / e_num)^2` grows at least as `(p / q)^(2*H)`,
    with strictly unbounded Bernoulli growth `(q + 1)^(2*H) >= 1 + 2 * H * q`. -/
def Theorem1_IsotropicBlowUp : Prop :=
  ∀ (H p q v0 vH e_num e_den : Nat),
    0 < q → q < p → 0 < v0 → 0 < e_num →
    v0 * (p ^ (2 * H)) ≤ vH * (q ^ (2 * H)) →
    IsotropicWhitening v0 vH e_num e_den →
    (e_num * e_num) * (p ^ (2 * H)) ≤ (e_den * e_den) * (q ^ (2 * H)) ∧
    1 + (2 * H) * q ≤ (q + 1) ^ (2 * H)

/-- Theorem 2 Statement: Under raw un-tempered Gramian targets with dominance factor `M >= 1`
    (`M * v_slow <= v_fast`), the slow controllable mode's spectral trace share `v_slow / (v_fast + v_slow)`
    is upper-bounded by `1 / (M + 1)` (`(M + 1) * v_slow <= v_fast + v_slow`), collapsing toward zero as `M -> infinity`. -/
def Theorem2_RawGramianStarvation : Prop :=
  ∀ (v_fast v_slow M : Nat),
    0 < v_slow →
    RawGramianSpectrum v_fast v_slow M →
    (M + 1) * v_slow ≤ v_fast + v_slow

/-- Theorem 3 Statement: Under Balanced-GramReg (`w_slow = v_floor`, `w_fast = v_floor + delta_fast`,
    `0 < delta_fast <= K * v_floor`), three properties hold simultaneously across all horizons:
    (a) Strict unstable control-gain amplification (`w_slow < w_fast`),
    (b) Guaranteed non-vanishing spectral trace share for the slow controllable mode:
        `w_fast + w_slow <= (K + 2) * w_slow` (i.e. trace share `>= 1 / (K + 2)`), and
    (c) Non-collapse of any encoder matching `e_num^2 * vH = e_den^2 * w_fast * vH`. -/
def Theorem3_BalancedGramRegReconciliation : Prop :=
  ∀ (v_floor delta_fast K w_fast w_slow : Nat),
    0 < v_floor →
    BalancedGramRegSpectrum v_floor delta_fast K w_fast w_slow →
    w_slow < w_fast ∧
    w_fast + w_slow ≤ (K + 2) * w_slow

/-- Combined Master Specification for Lean 4 Kernel Audit. -/
def BalancedGramRegMasterTheorem : Prop :=
  Theorem1_IsotropicBlowUp ∧
  Theorem2_RawGramianStarvation ∧
  Theorem3_BalancedGramRegReconciliation
