/-
  Formal Problem Statement for v1.5.0 Multi-Task Shared-Actuator Gramian Co-Training &
  Zero-Shot Sim-to-Wild Nullspace Invariance in Lean 4.36.0 (Discrete Integer Scalar Model):
    Theorem 17: (1) Multi-Task Shared-Actuator Signal-to-Edge Amplification (`M`-Task Co-Training) &
                    Zero-Signal Nullspace Rejection,
                (2) Universal Task-Blind Multi-Task Interference Lower Bound vs Zero-Regret Task-Intent Routing,
                (3) Digital-Twin (`Sim2Real` / `SADL` / `BC`) Table-Shader Shift Regret vs `U_world`
                    Gramian Nullspace Projection (`ker W_H \cap ker O_H -> 0`), and
                (4) 3-Camera (`Head + Left-Wrist + Right-Wrist`) Wrist Ego-Sweep Holonomy Filtering &
                    Head-Occlusion Precision Marginalization (`g_lw * tau_lw + g_rw * tau_rw > 0`).
-/

/-- Cross-multiplied 1-task controllable excitation energy `N * (b_fine * u)^2` on a weak/fine joint
    (such as wrist roll or gripper closure) across `N` single-task simulation transitions. -/
def SingleTaskFineJointScaledSignal (N b_fine u : Int) : Int :=
  N * ((b_fine * u) * (b_fine * u))

/-- Cross-multiplied `M`-task pooled controllable excitation energy `(M * N) * (b_fine * u)^2`
    when `M` distinct manipulation tasks share the same physical robot actuator kinematics `W_H`. -/
def MultiTaskSharedActuatorScaledSignal (M N b_fine u : Int) : Int :=
  (M * N) * ((b_fine * u) * (b_fine * u))

/-- Threshold capture predicate: scaled signal strictly clears finite-sample Wishart noise edge `C_wishart`. -/
def WishartCaptured (signal C_wishart : Int) : Prop :=
  C_wishart < signal

/-- Combined squared action error `(a_hat - g1)^2 + (a_hat - g2)^2` of any task-unconditioned policy
    outputting a single action `a_hat` from shared arm state `w_arm` across two tasks with targets `g1 != g2`. -/
def TaskBlindTwoTaskSqErr (a_hat g1 g2 : Int) : Int :=
  let e1 := a_hat - g1
  let e2 := a_hat - g2
  e1 * e1 + e2 * e2

/-- Task-intent-routed action `c_task * g2 + (1 - c_task) * g1` (`c_task in {0, 1}`) operating on
    `U_world = U_ctrl^shared (+) U_obj^(1) (+) ... (+) U_obj^(M)` augmented with task intent `c_task`. -/
def TaskIntentRoutedAction (c_task g1 g2 : Int) : Int :=
  c_task * g2 + (1 - c_task) * g1

/-- Coordinate-wise `U_world` Gramian projector: retains modes with non-zero controllability `g_ctrl != 0`
    or non-zero observability `g_obs != 0`, and zeroes `ker W_H \cap ker O_H` (`g_ctrl = 0 /\ g_obs = 0`). -/
def WorldSubspaceCoordProject (g_ctrl g_obs z : Int) : Int :=
  if g_ctrl = 0 ∧ g_obs = 0 then 0 else z

/-- Linear readout fitted in a Clean Digital-Twin simulator (`s_bg = s_sim`) where an action-blind
    regularizer (`SIGReg`, `SADL`, or `BC`) retains non-zero weight `c_bg != 0` on an uncontrolled
    table-color / shader channel `s_bg in ker W_H \cap ker O_H`. -/
def DigitalTwinFittedReadout (w_arm w_obj s_bg s_sim k_arm k_obj c_bg : Int) : Int :=
  k_arm * w_arm + k_obj * w_obj + c_bg * (s_bg - s_sim)

/-- `U_world`-projected readout (`Sim-to-Wild GramReg`): evaluates the same readout parameters
    `(k_arm, k_obj, c_bg)` after projecting arm (`g_arm_ctrl != 0`), object (`g_obj_obs != 0`), and
    uncontrolled/unobservable table-shader (`g_ctrl = 0, g_obs = 0`) coordinates through `WorldSubspaceCoordProject`. -/
def SimToWildWorldProjectedReadout
    (g_arm_ctrl g_obj_obs w_arm w_obj s_bg s_sim k_arm k_obj c_bg : Int) : Int :=
  DigitalTwinFittedReadout
    (WorldSubspaceCoordProject g_arm_ctrl 0 w_arm)
    (WorldSubspaceCoordProject 0 g_obj_obs w_obj)
    (WorldSubspaceCoordProject 0 0 s_bg)
    (WorldSubspaceCoordProject 0 0 s_sim)
    k_arm k_obj c_bg

/-- Innovation-threshold holonomy filter: keeps residual wrist coordinate `z` only when its conditional
    post-ego innovation `innov_energy` strictly exceeds `tau_holo` (`innov_energy = 0` for memoryless sweeps). -/
def HolonomyInnovationKeep (innov_energy tau_holo : Int) : Prop :=
  tau_holo < innov_energy

def HolonomyFilteredCoord (innov_energy tau_holo z : Int) : Int :=
  if tau_holo < innov_energy then z else 0

/-- Unpruned wrist-camera readout calibrated in simulation with backdrop-sweep gain `alpha_sim`
    (`psi_wrist = alpha * w_arm`), evaluated in a real room with backdrop gain `alpha_real`. -/
def UnprunedWristSweepReadout (w_arm k_arm k_wrist alpha_real alpha_sim : Int) : Int :=
  k_arm * w_arm + k_wrist * (alpha_real * w_arm - alpha_sim * w_arm)

/-- Holonomy-filtered wrist-camera readout where the zero-innovation backdrop sweep (`innov_energy = 0`)
    is gated through `HolonomyFilteredCoord 0 tau_holo` before policy evaluation. -/
def HolonomyFilteredWristReadout (tau_holo w_arm k_arm k_wrist alpha_real alpha_sim : Int) : Int :=
  k_arm * w_arm + k_wrist * (HolonomyFilteredCoord 0 tau_holo (alpha_real * w_arm - alpha_sim * w_arm))

/-- 3-camera (`Head`, `Left Wrist`, `Right Wrist`) directional precision numerator on an active axis `w_ax`:
    `tau_dyn * w_prior + (g_head * tau_head) * y_head + (g_lw * tau_lw) * y_lw + (g_rw * tau_rw) * y_rw`. -/
def ThreeCamBeliefNumerator
    (tau_dyn w_prior g_head tau_head y_head g_lw tau_lw y_lw g_rw tau_rw y_rw : Int) : Int :=
  tau_dyn * w_prior + (g_head * tau_head) * y_head + (g_lw * tau_lw) * y_lw + (g_rw * tau_rw) * y_rw

def ThreeCamTotalPrecision (tau_dyn g_head tau_head g_lw tau_lw g_rw tau_rw : Int) : Int :=
  tau_dyn + g_head * tau_head + g_lw * tau_lw + g_rw * tau_rw

def ThreeCamScaledResidual
    (tau_dyn w_prior g_head tau_head y_head g_lw tau_lw y_lw g_rw tau_rw y_rw w_ax : Int) : Int :=
  ThreeCamBeliefNumerator tau_dyn w_prior g_head tau_head y_head g_lw tau_lw y_lw g_rw tau_rw y_rw -
    (ThreeCamTotalPrecision tau_dyn g_head tau_head g_lw tau_lw g_rw tau_rw) * w_ax

/-- Theorem 17 Statement (Discrete Integer Scalar Model of Multi-Task Shared-Actuator Co-Training &
    Zero-Shot Sim-to-Wild Invariance):
    (1) **Multi-Task Shared-Actuator Signal Recovery (`M >= 2`) & Zero-Signal Nullspace Rejection:**
        For any fine controllable joint (`b_fine != 0, u != 0`) whose single-task scaled signal lies in
        `N * (b_fine * u)^2 <= C_wishart < M * N * (b_fine * u)^2` (`M >= 2`, `C_wishart >= 0`),
        single-task rank selection fails `WishartCaptured`, whereas `M`-task pooling strictly satisfies
        `WishartCaptured` and strictly dominates single-task signal, while zero-gain nullspace modes
        (`b_null = 0`) have zero pooled signal and are rejected for every `M`.
    (2) **Universal Task-Blind Interference Lower Bound vs Zero-Regret Task-Intent Routing:**
        Across any two distinct task goals `g1 != g2`, *every* task-unconditioned integer action `a_hat`
        satisfies `0 < (g1 - g2)^2 <= 2 * TaskBlindTwoTaskSqErr a_hat g1 g2`, whereas
        `TaskIntentRoutedAction` achieves exact `0` error on both `c_task = 0` and `c_task = 1`.
    (3) **Clean Digital-Twin Illusion vs `U_world`-Projected Table/Shader Shift Immunity:**
        `DigitalTwinFittedReadout` (`c_bg != 0`) achieves exact `0` error when `s_real = s_sim`, yet incurs
        squared `Sim-to-Wild` error `>= (c_bg * Delta_min)^2 > 0` whenever `|s_real - s_sim| >= Delta_min > 0`;
        applying `WorldSubspaceCoordProject` (`g_arm_ctrl != 0`, `g_obj_obs != 0`, `g_bg = (0, 0)`) achieves
        exact `0` transfer discrepancy for all `s_real` even with arbitrary non-zero `c_bg`.
    (4) **3-Camera (`Head + Dual-Wrist`) Wrist Ego-Sweep Filtering & Symmetric Head-Occlusion Contraction:**
        (a) Zero-innovation wrist backdrop sweeps (`innov = 0 <= tau_holo`) are rejected by
            `HolonomyInnovationKeep` and incur exact `0` error under `HolonomyFilteredWristReadout`, whereas
            `UnprunedWristSweepReadout` (`k_wrist != 0`) incurs `(k_wrist * (alpha_real - alpha_sim) * w_arm)^2 > 0`;
        (b) Under `Head` camera self-occlusion (`g_head = 0` with arbitrary corruption `xi_head`),
            `ThreeCamBeliefNumerator` is invariant to `xi_head`, and whenever at least one wrist camera supplies
            positive precision (`g_lw >= 0, tau_lw >= 0, g_rw >= 0, tau_rw >= 0, g_lw * tau_lw + g_rw * tau_rw > 0`),
            posterior residual error strictly contracts below open-loop dynamics drift `eps_dyn != 0`. -/
def Theorem17_MultiTaskCoTrainingAndSimToWildInvariance : Prop :=
  ∀ (M N b_fine u C_wishart g1 g2 g_arm_ctrl g_obj_obs w_arm w_obj s_sim s_real Delta_min k_arm k_obj c_bg
     tau_holo k_wrist alpha_sim alpha_real tau_dyn eps_dyn tau_head xi_head g_lw tau_lw g_rw tau_rw w_ax : Int),
    2 ≤ M →
    0 < N →
    b_fine ≠ 0 →
    u ≠ 0 →
    0 ≤ C_wishart →
    SingleTaskFineJointScaledSignal N b_fine u ≤ C_wishart →
    C_wishart < M * SingleTaskFineJointScaledSignal N b_fine u →
    g1 ≠ g2 →
    g_arm_ctrl ≠ 0 →
    g_obj_obs ≠ 0 →
    c_bg ≠ 0 →
    0 < Delta_min →
    Delta_min ≤ Int.natAbs (s_real - s_sim) →
    0 ≤ tau_holo →
    k_wrist ≠ 0 →
    alpha_real ≠ alpha_sim →
    w_arm ≠ 0 →
    0 < tau_dyn →
    eps_dyn ≠ 0 →
    0 ≤ g_lw →
    0 ≤ tau_lw →
    0 ≤ g_rw →
    0 ≤ tau_rw →
    0 < g_lw * tau_lw + g_rw * tau_rw →
    -- (1) Single-task sub-threshold failure vs M-task shared-actuator capture vs zero-signal nullspace rejection
    0 < SingleTaskFineJointScaledSignal N b_fine u ∧
    ¬ WishartCaptured (SingleTaskFineJointScaledSignal N b_fine u) C_wishart ∧
    WishartCaptured (MultiTaskSharedActuatorScaledSignal M N b_fine u) C_wishart ∧
    SingleTaskFineJointScaledSignal N b_fine u < MultiTaskSharedActuatorScaledSignal M N b_fine u ∧
    MultiTaskSharedActuatorScaledSignal M N 0 u = 0 ∧
    ¬ WishartCaptured (MultiTaskSharedActuatorScaledSignal M N 0 u) C_wishart ∧
    -- (2) Universal lower bound over ALL task-unconditioned actions vs exact zero task-intent routing error
    (∀ a_hat : Int, 0 < (g1 - g2) * (g1 - g2) ∧ (g1 - g2) * (g1 - g2) ≤ 2 * TaskBlindTwoTaskSqErr a_hat g1 g2) ∧
    TaskIntentRoutedAction 0 g1 g2 - g1 = 0 ∧
    TaskIntentRoutedAction 1 g1 g2 - g2 = 0 ∧
    -- (3) Clean digital-twin zero-error illusion vs positive Sim-to-Wild shift regret vs U_world projection invariance
    DigitalTwinFittedReadout w_arm w_obj s_sim s_sim k_arm k_obj c_bg - (k_arm * w_arm + k_obj * w_obj) = 0 ∧
    0 < (c_bg * Delta_min) * (c_bg * Delta_min) ∧
    (c_bg * Delta_min) * (c_bg * Delta_min) ≤
      (DigitalTwinFittedReadout w_arm w_obj s_real s_sim k_arm k_obj c_bg - (k_arm * w_arm + k_obj * w_obj)) *
      (DigitalTwinFittedReadout w_arm w_obj s_real s_sim k_arm k_obj c_bg - (k_arm * w_arm + k_obj * w_obj)) ∧
    SimToWildWorldProjectedReadout g_arm_ctrl g_obj_obs w_arm w_obj s_real s_sim k_arm k_obj c_bg -
      (k_arm * w_arm + k_obj * w_obj) = 0 ∧
    -- (4a) Zero-innovation wrist-sweep rejection & zero filtered error vs positive unpruned Sim-to-Wild error
    ¬ HolonomyInnovationKeep 0 tau_holo ∧
    HolonomyFilteredWristReadout tau_holo w_arm k_arm k_wrist alpha_real alpha_sim - k_arm * w_arm = 0 ∧
    0 < (UnprunedWristSweepReadout w_arm k_arm k_wrist alpha_real alpha_sim - k_arm * w_arm) *
        (UnprunedWristSweepReadout w_arm k_arm k_wrist alpha_real alpha_sim - k_arm * w_arm) ∧
    -- (4b) 3-camera Head-occlusion exact corruption invariance & symmetric wrist-camera posterior contraction
    ThreeCamBeliefNumerator tau_dyn (w_ax + eps_dyn) 0 tau_head (w_ax + xi_head) g_lw tau_lw w_ax g_rw tau_rw w_ax =
      ThreeCamBeliefNumerator tau_dyn (w_ax + eps_dyn) 0 tau_head w_ax g_lw tau_lw w_ax g_rw tau_rw w_ax ∧
    (ThreeCamScaledResidual tau_dyn (w_ax + eps_dyn) 0 tau_head (w_ax + xi_head) g_lw tau_lw w_ax g_rw tau_rw w_ax w_ax) *
      (ThreeCamScaledResidual tau_dyn (w_ax + eps_dyn) 0 tau_head (w_ax + xi_head) g_lw tau_lw w_ax g_rw tau_rw w_ax w_ax) <
      ((ThreeCamTotalPrecision tau_dyn 0 tau_head g_lw tau_lw g_rw tau_rw) * eps_dyn) *
      ((ThreeCamTotalPrecision tau_dyn 0 tau_head g_lw tau_lw g_rw tau_rw) * eps_dyn)
