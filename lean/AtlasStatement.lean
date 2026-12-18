/-
  Formal Problem Statement for v0.3.0 Atlas-GramReg on Closed Rotary Manifolds S^1 (Lean 4.36.0):
    Theorem 6: Closed-Loop Zero-Integral Cancellation of Global Tangents vs. Local-Chart Positivity
-/

/-- Telescoping sum of discrete tangent increments `h(i+1) - h(i)` over `k` steps starting at `0`. -/
def TangentSum (h : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => TangentSum h k + (h (k + 1) - h k)

/-- Theorem 6 Statement:
    For any smooth/periodic single-valued embedding `h` around a closed rotary cycle of period `N`
    (`h N = h 0`, discrete `S^1`):
      (a) The global tangent sum around the full cycle vanishes identically (`TangentSum h N = 0`),
          proving that single-chart global control sensitivity averages opposing hemispheres to zero.
      (b) Whenever an intermediate posture `m` (`0 < m < N`, e.g. 180-deg downward vs 0-deg upright)
          is separated by the encoder (`h m != h 0`), partitioning `S^1` into two local charts `[0, m]`
          and `[m, N]` yields strictly positive squared chart sensitivity on BOTH charts:
          `(h m - h 0)^2 > 0` and `(h N - h m)^2 > 0`. -/
def Theorem6_ClosedLoopZeroSumVsLocalChartAtlas : Prop :=
  ∀ (h : Nat → Int) (N m : Nat),
    h N = h 0 →
    h m ≠ h 0 →
    TangentSum h N = 0 ∧
    0 < (h m - h 0) * (h m - h 0) ∧
    0 < (h N - h m) * (h N - h m)
