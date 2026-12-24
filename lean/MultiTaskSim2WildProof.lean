import MultiTaskSim2WildStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 17
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_nonneg_int (z : Int) : 0 ≤ z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    omega
  · subst heq
    decide
  · have hpos : 0 < z * z := Int.mul_pos hgt hgt
    omega

private theorem sq_pos_of_ne_zero {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    exact hmul
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem sq_ge_of_le_natAbs {D z : Int} (hD : 0 ≤ D) (hle : D ≤ (Int.natAbs z : Int)) :
    D * D ≤ z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hle_neg : D ≤ -z := by omega
    have hb : 0 ≤ -z := by omega
    have h1 : D * D ≤ D * (-z) := Int.mul_le_mul_of_nonneg_left hle_neg hD
    have h2 : D * (-z) ≤ (-z) * (-z) := Int.mul_le_mul_of_nonneg_right hle_neg hb
    have hsq : D * D ≤ (-z) * (-z) := by omega
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hsq
    exact hsq
  · subst heq
    have hD0 : D = 0 := by omega
    subst hD0
    decide
  · have hle_pos : D ≤ z := by omega
    have hb : 0 ≤ z := by omega
    have h1 : D * D ≤ D * z := Int.mul_le_mul_of_nonneg_left hle_pos hD
    have h2 : D * z ≤ z * z := Int.mul_le_mul_of_nonneg_right hle_pos hb
    omega

private theorem sq_strict_mono_pos_int {a b : Int} (ha : 0 < a) (hab : a < b) : a * a < b * b := by
  have hb : 0 < b := by omega
  have h1 : a * a < a * b := Int.mul_lt_mul_of_pos_left hab ha
  have h2 : a * b < b * b := Int.mul_lt_mul_of_pos_right hab hb
  omega

private theorem mul_sq_comm (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) := by
  rw [Int.mul_assoc, ← Int.mul_assoc b a b, Int.mul_comm b a, Int.mul_assoc, ← Int.mul_assoc]

private theorem ne_zero_mul {a b : Int} (ha : a ≠ 0) (hb : b ≠ 0) : a * b ≠ 0 := by
  intro hz
  rcases Int.mul_eq_zero.mp hz with ha0 | hb0
  · exact ha ha0
  · exact hb hb0

/-- Exact integer parallelogram identity: `(u1 + u2)^2 + (u2 - u1)^2 = 2 * (u1^2 + u2^2)`. -/
private theorem parallelogram_sq_int (u1 u2 : Int) :
    (u1 + u2) * (u1 + u2) + (u2 - u1) * (u2 - u1) = 2 * (u1 * u1 + u2 * u2) := by
  have hexp1 : (u1 + u2) * (u1 + u2) = u1 * u1 + u1 * u2 + (u2 * u1 + u2 * u2) := by
    rw [Int.mul_add, Int.add_mul, Int.add_mul]
    omega
  have hsub : u2 - u1 = u2 + (-u1) := Int.sub_eq_add_neg
  have hexp2 : (u2 - u1) * (u2 - u1) = u2 * u2 - u2 * u1 - u1 * u2 + u1 * u1 := by
    rw [hsub, Int.mul_add, Int.add_mul, Int.add_mul]
    rw [Int.mul_neg, Int.neg_mul, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega
  have hcomm : u2 * u1 = u1 * u2 := Int.mul_comm u2 u1
  rw [hexp1, hexp2, hcomm]
  have hrhs : 2 * (u1 * u1 + u2 * u2) = (u1 * u1 + u2 * u2) + (u1 * u1 + u2 * u2) := by omega
  rw [hrhs]
  omega

private theorem three_cam_head_occ_res
    (tau_dyn w_ax eps_dyn tau_head y_head g_lw tau_lw g_rw tau_rw : Int) :
    ThreeCamScaledResidual tau_dyn (w_ax + eps_dyn) 0 tau_head y_head g_lw tau_lw w_ax g_rw tau_rw w_ax w_ax =
      tau_dyn * eps_dyn := by
  unfold ThreeCamScaledResidual ThreeCamBeliefNumerator ThreeCamTotalPrecision
  simp only [Int.zero_mul]
  rw [Int.mul_add, Int.add_mul, Int.add_mul, Int.add_mul]
  omega

theorem theorem17_multitask_cotraining_and_sim2wild_proof :
    Theorem17_MultiTaskCoTrainingAndSimToWildInvariance := by
  intro M N b_fine u C_wishart g1 g2 g_arm_ctrl g_obj_obs w_arm w_obj s_sim s_real Delta_min k_arm k_obj c_bg
  intro tau_holo k_wrist alpha_sim alpha_real tau_dyn eps_dyn tau_head xi_head g_lw tau_lw g_rw tau_rw w_ax
  intro hM hN hbf hu hC_nn h1le hM_gt hg_ne hga_ne hgo_ne hcbg_ne hD_pos hD_le hth_nn hkw_ne halpha_ne hwarm_ne
  intro htd_pos heps_ne _hglw_nn _htlw_nn _hgrw_nn _htrw_nn hwrist_pos
  have hbu_sq : 0 < (b_fine * u) * (b_fine * u) := sq_pos_of_ne_zero (ne_zero_mul hbf hu)
  have h1_pos : 0 < SingleTaskFineJointScaledSignal N b_fine u := by
    unfold SingleTaskFineJointScaledSignal
    exact Int.mul_pos hN hbu_sq
  have hM_eq : MultiTaskSharedActuatorScaledSignal M N b_fine u =
      M * SingleTaskFineJointScaledSignal N b_fine u := by
    unfold SingleTaskFineJointScaledSignal MultiTaskSharedActuatorScaledSignal
    rw [Int.mul_assoc M N ((b_fine * u) * (b_fine * u))]
  have h2_le_M : 2 * SingleTaskFineJointScaledSignal N b_fine u ≤
      MultiTaskSharedActuatorScaledSignal M N b_fine u := by
    rw [hM_eq]
    exact Int.mul_le_mul_of_nonneg_right hM (Int.le_of_lt h1_pos)
  have h0_null : MultiTaskSharedActuatorScaledSignal M N 0 u = 0 := by
    unfold MultiTaskSharedActuatorScaledSignal
    simp only [Int.zero_mul, Int.mul_zero]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1a) Single-task fine-joint scaled signal is strictly positive
    exact h1_pos
  · -- (1b) Single-task scaled signal fails WishartCaptured (using h1le: E_1 <= C_wishart)
    unfold WishartCaptured
    omega
  · -- (1c) M-task shared-actuator co-training strictly satisfies WishartCaptured for general M >= 2
    unfold WishartCaptured
    rw [hM_eq]
    exact hM_gt
  · -- (1d) M-task shared-actuator co-training strictly dominates single-task signal
    omega
  · -- (1e) Zero-gain nullspace mode (b_null = 0) has exact zero pooled signal for all M
    exact h0_null
  · -- (1f) Zero-gain nullspace mode is rejected by WishartCaptured for all M and C_wishart >= 0
    unfold WishartCaptured
    rw [h0_null]
    omega
  · -- (2a) Universal interference lower bound for EVERY task-unconditioned integer action a_hat
    intro a_hat
    have hdiff_ne : g1 - g2 ≠ 0 := by omega
    refine ⟨sq_pos_of_ne_zero hdiff_ne, ?_⟩
    unfold TaskBlindTwoTaskSqErr
    dsimp only
    have hpar := parallelogram_sq_int (a_hat - g1) (a_hat - g2)
    have hdiff_eq : (a_hat - g2) - (a_hat - g1) = g1 - g2 := by omega
    rw [hdiff_eq] at hpar
    have hsum_nn : 0 ≤ ((a_hat - g1) + (a_hat - g2)) * ((a_hat - g1) + (a_hat - g2)) :=
      sq_nonneg_int ((a_hat - g1) + (a_hat - g2))
    omega
  · -- (2b) Task-intent routing achieves exact 0 error on Task 1 (c_task = 0)
    unfold TaskIntentRoutedAction
    omega
  · -- (2c) Task-intent routing achieves exact 0 error on Task 2 (c_task = 1)
    unfold TaskIntentRoutedAction
    omega
  · -- (3a) Clean digital-twin zero-error illusion when s_real = s_sim
    unfold DigitalTwinFittedReadout
    have h0 : s_sim - s_sim = 0 := by omega
    rw [h0, Int.mul_zero]
    omega
  · -- (3b) Strictly positive Sim-to-Wild regret floor (c_bg * Delta_min)^2 > 0
    have hD_ne : Delta_min ≠ 0 := by omega
    exact sq_pos_of_ne_zero (ne_zero_mul hcbg_ne hD_ne)
  · -- (3c) Action-blind digital-twin readout incurs squared error >= (c_bg * Delta_min)^2 under table/shader shift
    unfold DigitalTwinFittedReadout
    have hdiff :
        (k_arm * w_arm + k_obj * w_obj + c_bg * (s_real - s_sim)) - (k_arm * w_arm + k_obj * w_obj) =
          c_bg * (s_real - s_sim) := by omega
    rw [hdiff]
    rw [mul_sq_comm c_bg Delta_min, mul_sq_comm c_bg (s_real - s_sim)]
    have hD_nn : 0 ≤ Delta_min := by omega
    have hshift_sq : Delta_min * Delta_min ≤ (s_real - s_sim) * (s_real - s_sim) :=
      sq_ge_of_le_natAbs hD_nn hD_le
    have hc_nn : 0 ≤ c_bg * c_bg := sq_nonneg_int c_bg
    exact Int.mul_le_mul_of_nonneg_left hshift_sq hc_nn
  · -- (3d) U_world Gramian nullspace projection zeroes ker W_H \cap ker O_H table shifts for arbitrary c_bg != 0
    unfold SimToWildWorldProjectedReadout DigitalTwinFittedReadout WorldSubspaceCoordProject
    have h_arm_p : (if g_arm_ctrl = 0 ∧ (0 : Int) = 0 then 0 else w_arm) = w_arm := by
      split
      · next h => exact False.elim (hga_ne h.1)
      · rfl
    have h_obj_p : (if (0 : Int) = 0 ∧ g_obj_obs = 0 then 0 else w_obj) = w_obj := by
      split
      · next h => exact False.elim (hgo_ne h.2)
      · rfl
    have h_bg_r : (if (0 : Int) = 0 ∧ (0 : Int) = 0 then 0 else s_real) = 0 := by
      split
      · rfl
      · next h => exact False.elim (h ⟨rfl, rfl⟩)
    have h_bg_s : (if (0 : Int) = 0 ∧ (0 : Int) = 0 then 0 else s_sim) = 0 := by
      split
      · rfl
      · next h => exact False.elim (h ⟨rfl, rfl⟩)
    rw [h_arm_p, h_obj_p, h_bg_r, h_bg_s]
    have h0_sub : (0 : Int) - 0 = 0 := by decide
    rw [h0_sub, Int.mul_zero]
    omega
  · -- (4a.i) Zero-innovation wrist backdrop sweep is rejected by HolonomyInnovationKeep for tau_holo >= 0
    unfold HolonomyInnovationKeep
    omega
  · -- (4a.ii) Holonomy-filtered wrist readout incurs exact 0 transfer error across arbitrary room backdrop shift
    unfold HolonomyFilteredWristReadout HolonomyFilteredCoord
    have h_not_lt : ¬ (tau_holo < 0) := by omega
    simp only [h_not_lt, ite_false, Int.mul_zero]
    omega
  · -- (4a.iii) Unpruned wrist-camera background-sweep Sim-to-Wild error is strictly positive
    unfold UnprunedWristSweepReadout
    have hw_diff :
        (k_arm * w_arm + k_wrist * (alpha_real * w_arm - alpha_sim * w_arm)) - k_arm * w_arm =
          k_wrist * ((alpha_real - alpha_sim) * w_arm) := by
      have hsub_m : alpha_real * w_arm - alpha_sim * w_arm = (alpha_real - alpha_sim) * w_arm := by
        rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul]
      rw [hsub_m]
      omega
    rw [hw_diff]
    have ha_diff : alpha_real - alpha_sim ≠ 0 := by omega
    exact sq_pos_of_ne_zero (ne_zero_mul hkw_ne (ne_zero_mul ha_diff hwarm_ne))
  · -- (4b.i) 3-camera Head-occlusion exact corruption invariance
    unfold ThreeCamBeliefNumerator
    simp only [Int.zero_mul]
  · -- (4b.ii) Either active wrist camera (g_lw * tau_lw + g_rw * tau_rw > 0) strictly contracts posterior error
    rw [three_cam_head_occ_res]
    unfold ThreeCamTotalPrecision
    have h0h : (0 : Int) * tau_head = 0 := Int.zero_mul tau_head
    rw [h0h]
    have htot_eq : tau_dyn + 0 + g_lw * tau_lw + g_rw * tau_rw = tau_dyn + (g_lw * tau_lw + g_rw * tau_rw) := by omega
    rw [htot_eq]
    rw [mul_sq_comm tau_dyn eps_dyn, mul_sq_comm (tau_dyn + (g_lw * tau_lw + g_rw * tau_rw)) eps_dyn]
    have heps_sq : 0 < eps_dyn * eps_dyn := sq_pos_of_ne_zero heps_ne
    have htau_lt : tau_dyn < tau_dyn + (g_lw * tau_lw + g_rw * tau_rw) := by omega
    have htau_sq :
        tau_dyn * tau_dyn <
          (tau_dyn + (g_lw * tau_lw + g_rw * tau_rw)) * (tau_dyn + (g_lw * tau_lw + g_rw * tau_rw)) :=
      sq_strict_mono_pos_int htd_pos htau_lt
    exact Int.mul_lt_mul_of_pos_right htau_sq heps_sq
