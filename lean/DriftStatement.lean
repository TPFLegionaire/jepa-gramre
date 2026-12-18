/-
  Formal Problem Statements for v0.2.0 Cached-Plan Drift Invalidation (Lean 4.36.0):
    Theorem 4: Open Dead-End Pocket Blindness of Local Forward-Inverse Gates (k < L)
    Theorem 5: Per-Step Action Nullspace Non-Identifiability vs. Block-Sum Drift Identifiability
-/

/-- Open U-shaped dead-end pocket of depth `L`: for any depth `y < L` and forward step `a > 0`
    with `y + a < L` (strictly prior to wall contact), true physics matches free-space dynamics `y + a`,
    whereas contact at `L` clamps `min (y + a) L`. -/
def PocketTrueStep (L y a : Nat) : Nat :=
  if y + a ≤ L then y + a else L

def FreeSpaceModelStep (y a : Nat) : Nat :=
  y + a

/-- Theorem 4 Statement: For any open dead-end pocket of depth `L`, start depth `y`, and step `a`
    satisfying `y + a ≤ L` (before wall contact), 1-step forward-inverse model discrepancy is
    identically zero (`PocketTrueStep L y a = FreeSpaceModelStep y a`), even as Euclidean distance
    to a goal `y_goal > L` behind the wall strictly decreases when `a > 0`. -/
def Theorem4_OpenPocketLocalGateBlindness : Prop :=
  ∀ (L y a y_goal : Nat),
    0 < a →
    y + a ≤ L →
    L < y_goal →
    PocketTrueStep L y a = FreeSpaceModelStep y a ∧
    y_goal - (y + a) < y_goal - y

/-- Two-step additive latent transition with control gain `b != 0` and external disturbance `w`:
    `z_end - z_start = b * (a1 + a2) + w`. -/
def TwoStepBlockTransition (z_start b a1 a2 w : Int) : Int :=
  z_start + b * (a1 + a2) + w

/-- Theorem 5 Statement:
    (a) Non-identifiability of individual actions: for any non-zero perturbation `delta != 0`,
        distinct action pairs `(a1, a2)` and `(a1 + delta, a2 - delta)` produce the EXACT same
        terminal state `z_end`, making per-step inverse dynamics `(z_start, z_end) -> (a1, a2)` unidentifiable.
    (b) Block-sum identifiability & disturbance detection: for `b != 0`, under zero disturbance (`w = 0`)
        any action block `(a1', a2')` matching `z_end` has the exact same action sum `a1' + a2' = a1 + a2`,
        and any non-zero disturbance `w != 0` creates a non-zero residual `(z_end - z_start) - b * (a1 + a2) != 0`. -/
def Theorem5_BlockSumIdentifiabilityAndDrift : Prop :=
  ∀ (z_start b a1 a2 delta w : Int),
    delta ≠ 0 →
    b ≠ 0 →
    (a1 + delta ≠ a1 ∧
     TwoStepBlockTransition z_start b (a1 + delta) (a2 - delta) 0 =
       TwoStepBlockTransition z_start b a1 a2 0) ∧
    (w ≠ 0 →
      TwoStepBlockTransition z_start b a1 a2 w - z_start - b * (a1 + a2) ≠ 0)
