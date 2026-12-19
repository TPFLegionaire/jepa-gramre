/-
  Formal Problem Statement for v0.8.0 Auto-Rank SNR-Gramian & Ambient Visitation Frame (Lean 4.36.0):
    Theorem 11: Marchenko-Pastur Precision-Studentized Rank Separation
                and Ambient-Frame Visitation Basis-Rotation Invariance
-/

/-- Unstudentized empirical 1-step Gramian energy `g^2` on an axis with empirical slope `g`. -/
def UnstudentizedGramianEnergy (g : Int) : Int :=
  g * g

/-- Cross-multiplied Marchenko-Pastur acceptance predicate `g^2 > tau_mp * sigma_sq`
    (integer-cleared form of `(g^2 / sigma_sq) > tau_mp` for `sigma_sq > 0`). -/
def ExceedsMarchenkoPasturEdge (g sigma_sq tau_mp : Int) : Prop :=
  tau_mp * sigma_sq < g * g

/-- Squared distance in canonical 2D controllable subspace coordinates `(dx, dy)`. -/
def CanonicalSubspaceDistSq (dx dy : Int) : Int :=
  dx * dx + dy * dy

/-- Squared distance when historical ambient state is lazily re-projected under a 90-degree
    orthogonal basis rotation `(dx, dy) -> (-dy, dx)` alongside the query point. -/
def AmbientReprojectedDistSq (dx dy : Int) : Int :=
  (-dy) * (-dy) + dx * dx

/-- Squared coordinate mismatch between a rotated query `(-y, x)` and a stale cached
    pre-rotation subspace entry `(x, y)` stored before `U_ctrl` rotated. -/
def StaleCachedSubspaceDriftSq (x y : Int) : Int :=
  ((-y) - x) * ((-y) - x) + (x - y) * (x - y)

/-- Theorem 11 Statement (`Auto-Rank SNR-Gramian & Ambient Visitation Invariance`):
    (1) Unstudentized Noisy-TV Rank Spoofing:
        Whenever finite-sample Noisy-TV slope fluctuation `e_tv` has larger raw magnitude than a
        clean physical actuator `b_ctrl` (`0 < b_ctrl < e_tv` because `sigma_tv_sq >> sigma_ctrl_sq`),
        unstudentized Gramian energy falsely ranks the Noisy-TV axis above the controllable axis:
          `UnstudentizedGramianEnergy b_ctrl < UnstudentizedGramianEnergy e_tv`.
    (2) Marchenko-Pastur Studentized Exact Rank Recovery:
        Whenever `tau_mp * sigma_ctrl_sq < b_ctrl^2` and `e_tv^2 <= tau_mp * sigma_tv_sq`,
        precision studentization accepts the controllable mode and rejects the Noisy-TV mode
        without any oracle `subspace_dim` hint:
          `ExceedsMarchenkoPasturEdge b_ctrl sigma_ctrl_sq tau_mp` and
          `¬ ExceedsMarchenkoPasturEdge e_tv sigma_tv_sq tau_mp`.
    (3) Ambient-Frame Visitation Exact Rotation Invariance vs. Stale Subspace Drift:
        Re-projecting stored ambient latents under an orthogonal basis update preserves exact
        squared distance (`AmbientReprojectedDistSq dx dy = CanonicalSubspaceDistSq dx dy`),
        whereas stale cached subspace coordinates suffer strictly positive drift
        `StaleCachedSubspaceDriftSq x y = 2 * (x^2 + y^2) > 0` for any nonzero `x > 0`. -/
def Theorem11_AutoRankAndAmbientFrameInvariance : Prop :=
  ∀ (b_ctrl e_tv sigma_ctrl_sq sigma_tv_sq tau_mp dx dy x y : Int),
    0 < b_ctrl →
    b_ctrl < e_tv →
    tau_mp * sigma_ctrl_sq < b_ctrl * b_ctrl →
    e_tv * e_tv ≤ tau_mp * sigma_tv_sq →
    0 < x →
    UnstudentizedGramianEnergy b_ctrl < UnstudentizedGramianEnergy e_tv ∧
    ExceedsMarchenkoPasturEdge b_ctrl sigma_ctrl_sq tau_mp ∧
    ¬ ExceedsMarchenkoPasturEdge e_tv sigma_tv_sq tau_mp ∧
    AmbientReprojectedDistSq dx dy = CanonicalSubspaceDistSq dx dy ∧
    StaleCachedSubspaceDriftSq x y = 2 * (x * x + y * y) ∧
    0 < StaleCachedSubspaceDriftSq x y
