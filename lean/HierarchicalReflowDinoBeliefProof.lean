import HierarchicalReflowDinoBeliefStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 20
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_nonneg_t20 (z : Int) : 0 ≤ z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    omega
  · subst heq
    decide
  · have hmul : 0 < z * z := Int.mul_pos hgt hgt
    omega

private theorem sq_pos_of_ne_zero_t20 {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    exact hmul
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem direct_lock_bypass_false_t20 {q_target : Int} (hq : q_target ≠ 0) (u_btn u_drw : Int) :
    DirectLockBypassPossible q_target u_btn u_drw = false := by
  unfold DirectLockBypassPossible StepLatchDrawer
  dsimp only
  apply decide_eq_false
  intro h_eq
  exact hq h_eq.2.symm

private theorem direct_terminal_one_step_trapped_t20 (K_b K_q q_target : Int) :
    let s0 : LatchDrawerState := { b := 0, q := 0 }
    let sg : LatchDrawerState := { b := 0, q := q_target }
    let a := DirectTerminalOneStepAct K_b K_q s0 sg
    StepLatchDrawer s0 a.1 a.2 = s0 := by
  dsimp only [DirectTerminalOneStepAct, StepLatchDrawer]
  have hsub : (0 : Int) - 0 = 0 := rfl
  rw [hsub, Int.mul_zero]
  rfl

private theorem direct_terminal_trapped_t20 (K_b K_q q_target : Int) :
    RolloutDirectTerminal3 K_b K_q { b := 0, q := 0 } { b := 0, q := q_target } = { b := 0, q := 0 } := by
  unfold RolloutDirectTerminal3
  dsimp only
  have h1 := direct_terminal_one_step_trapped_t20 K_b K_q q_target
  dsimp only at h1
  rw [h1, h1, h1]

private theorem voronoi_reflow_solves_3stage_t20
    {b_open q_target : Int}
    (hb : b_open ≠ 0)
    (hq : q_target ≠ 0)
    (z_bg0 z_bg1 z_bg2 z_bg_goal : Int) :
    RolloutVoronoiReflow3 b_open { b := 0, q := 0 } { b := 0, q := q_target } z_bg0 z_bg1 z_bg2 z_bg_goal =
      { b := 0, q := q_target } := by
  have hb_zero_eq : decide ((0 : Int) = 0) = true := rfl
  have hq_neq : decide ((0 : Int) ≠ q_target) = true := decide_eq_true (Ne.symm hq)
  have hb_open_eq : decide (b_open = 0) = false := decide_eq_false hb
  have hq_self_neq : decide (q_target ≠ q_target) = false := decide_eq_false (fun h => h rfl)
  have h_w0 :
      SelectVoronoiSubgoal20 b_open { b := 0, q := 0 } { b := 0, q := q_target } z_bg0 z_bg_goal =
        { b := b_open, q := 0 } := by
    unfold SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    rw [hb_zero_eq, hq_neq]
    rfl
  have h_s1 :
      StepLatchDrawer { b := 0, q := 0 } (b_open - 0) (0 - 0) = { b := b_open, q := 0 } := by
    unfold StepLatchDrawer
    dsimp only
    have hb1 : (0 : Int) + (b_open - 0) = b_open := by omega
    rw [hb1]
    rfl
  have h_w1 :
      SelectVoronoiSubgoal20 b_open { b := b_open, q := 0 } { b := 0, q := q_target } z_bg1 z_bg_goal =
        { b := b_open, q := q_target } := by
    unfold SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    rw [hb_open_eq, hq_neq]
    rfl
  have h_s2 :
      StepLatchDrawer { b := b_open, q := 0 } (b_open - b_open) (q_target - 0) =
        { b := b_open, q := q_target } := by
    unfold StepLatchDrawer
    dsimp only
    have hb2 : b_open + (b_open - b_open) = b_open := by omega
    have hq2 : (0 : Int) + (q_target - 0) = q_target := by omega
    rw [hb2, hb_open_eq, hq2]
    rfl
  have h_w2 :
      SelectVoronoiSubgoal20 b_open { b := b_open, q := q_target } { b := 0, q := q_target } z_bg2 z_bg_goal =
        { b := 0, q := q_target } := by
    unfold SelectVoronoiSubgoal20 ProjectLatchWorld20
    dsimp only
    rw [hb_open_eq, hq_self_neq]
    rfl
  have h_s3 :
      StepLatchDrawer { b := b_open, q := q_target } (0 - b_open) (q_target - q_target) =
        { b := 0, q := q_target } := by
    unfold StepLatchDrawer
    dsimp only
    have hb3 : b_open + (0 - b_open) = 0 := by omega
    have hq3 : q_target + (q_target - q_target) = q_target := by omega
    rw [hb3, hb_open_eq, hq3]
    rfl
  unfold RolloutVoronoiReflow3
  dsimp only
  rw [h_w0]
  dsimp only [WaypointOneStepReflowAct, ProjectLatchWorld20]
  rw [h_s1, h_w1]
  dsimp only [WaypointOneStepReflowAct, ProjectLatchWorld20]
  rw [h_s2, h_w2]
  dsimp only [WaypointOneStepReflowAct, ProjectLatchWorld20]
  exact h_s3

private theorem two_scene_aliasing_lower_bound_t20 (a L_slot : Int) :
    2 * (L_slot * L_slot) ≤ TwoSceneObjectRegretSq a a L_slot := by
  unfold TwoSceneObjectRegretSq
  have hexp :
      (a - -L_slot) * (a - -L_slot) + (a - L_slot) * (a - L_slot) =
        2 * (a * a) + 2 * (L_slot * L_slot) := by
    have h1 : a - -L_slot = a + L_slot := by omega
    rw [h1]
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have hcomm : a * L_slot = L_slot * a := Int.mul_comm a L_slot
    rw [hcomm]
    omega
  rw [hexp]
  have ha2 : 0 ≤ a * a := sq_nonneg_t20 a
  omega

private theorem affine_center_surround_equiv_t20 (a_gain b_off x_fg x_bg : Int) :
    LocalCenterSurround2 (AffinePixelShift a_gain b_off x_fg) (AffinePixelShift a_gain b_off x_bg) =
      a_gain * LocalCenterSurround2 x_fg x_bg := by
  unfold LocalCenterSurround2 AffinePixelShift
  have h_lhs :
      2 * (a_gain * x_fg + b_off) - (a_gain * x_fg + b_off + (a_gain * x_bg + b_off)) =
        a_gain * x_fg - a_gain * x_bg := by
    omega
  have h_rhs : a_gain * (2 * x_fg - (x_fg + x_bg)) = a_gain * x_fg - a_gain * x_bg := by
    have h_in : 2 * x_fg - (x_fg + x_bg) = x_fg - x_bg := by omega
    rw [h_in, Int.mul_sub]
  rw [h_lhs, h_rhs]

/-- Complete Machine-Checked Proof of Theorem 20. -/
theorem theorem20_subgoal_reflow_dino_belief_proof :
    Theorem20HierarchicalReflowDinoBeliefAndAffineRetinaStatement := by
  intro K_b K_q q_target b_open u_btn u_drw
    z_bg0 z_bg1 z_bg2 z_bg_goal K_ode N_cand
    t_bread t_can L_slot a_global
    tau_prior tau_av tau_wr w_av w_wr w_true z_dead_av z_dead_wr
    a_gain b_off x_fg x_bg x_dead
    hq_ne hb_ne hkode_ge2 hncand_ge1 hL_ne htp_pos htw_pos hwav_ne hdead_ne hagain_pos hboff_ne hfg_ne
  dsimp only
  have h_bypass := direct_lock_bypass_false_t20 hq_ne u_btn u_drw
  have h_trapped := direct_terminal_trapped_t20 K_b K_q q_target
  have h_dir_err :
      LatchDrawerErrSq (RolloutDirectTerminal3 K_b K_q { b := 0, q := 0 } { b := 0, q := q_target })
        { b := 0, q := q_target } = q_target * q_target := by
    rw [h_trapped]
    unfold LatchDrawerErrSq
    dsimp only
    have hneg_sq : (0 - q_target) * (0 - q_target) = q_target * q_target := by
      have h0q : 0 - q_target = -q_target := by omega
      rw [h0q, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [hneg_sq]
    omega
  have hq_sq_pos : 0 < q_target * q_target := sq_pos_of_ne_zero_t20 hq_ne
  have h_dir_pos :
      0 < LatchDrawerErrSq (RolloutDirectTerminal3 K_b K_q { b := 0, q := 0 } { b := 0, q := q_target })
        { b := 0, q := q_target } := by
    rw [h_dir_err]
    exact hq_sq_pos
  have h_vor := voronoi_reflow_solves_3stage_t20 hb_ne hq_ne z_bg0 z_bg1 z_bg2 z_bg_goal
  have h_vor_err :
      LatchDrawerErrSq
        (RolloutVoronoiReflow3 b_open { b := 0, q := 0 } { b := 0, q := q_target } z_bg0 z_bg1 z_bg2 z_bg_goal)
        { b := 0, q := q_target } = 0 := by
    rw [h_vor]
    unfold LatchDrawerErrSq
    dsimp only
    have hqq : q_target - q_target = 0 := by omega
    rw [hqq]
    decide
  have h_evals : 1 < K_ode * N_cand := by
    have h2 : 2 * 1 ≤ K_ode * N_cand := Int.mul_le_mul hkode_ge2 hncand_ge1 (by decide) (by omega)
    omega
  have h_pool_alias : GlobalPatchSumPool2 t_bread t_can = GlobalPatchSumPool2 t_can t_bread := by
    unfold GlobalPatchSumPool2
    omega
  have h_reg_lb := two_scene_aliasing_lower_bound_t20 a_global L_slot
  have hL_sq_pos : 0 < L_slot * L_slot := sq_pos_of_ne_zero_t20 hL_ne
  have h_reg_pos : 0 < TwoSceneObjectRegretSq a_global a_global L_slot := by omega
  have h_sp_a : SpotlightKeypointCoord2 1 0 L_slot = -L_slot := by
    unfold SpotlightKeypointCoord2
    omega
  have h_sp_b : SpotlightKeypointCoord2 0 1 L_slot = L_slot := by
    unfold SpotlightKeypointCoord2
    omega
  have h_sp_zero :
      TwoSceneObjectRegretSq (SpotlightKeypointCoord2 1 0 L_slot) (SpotlightKeypointCoord2 0 1 L_slot) L_slot = 0 := by
    rw [h_sp_a, h_sp_b]
    unfold TwoSceneObjectRegretSq
    have h1 : -L_slot - -L_slot = 0 := by omega
    have h2 : L_slot - L_slot = 0 := by omega
    rw [h1, h2]
    decide
  have h_concat_pos : 0 < UnweightedDualCamErrSq w_av w_wr z_dead_av w_true w_true := by
    unfold UnweightedDualCamErrSq
    dsimp only
    have h_diff : (w_av * z_dead_av + w_wr * w_true) - (w_av + w_wr) * w_true = w_av * (z_dead_av - w_true) := by
      rw [Int.add_mul, Int.mul_sub]
      omega
    rw [h_diff]
    have h_dz_ne : z_dead_av - w_true ≠ 0 := by omega
    exact sq_pos_of_ne_zero_t20 (Int.mul_ne_zero hwav_ne h_dz_ne)
  have h_bel_single :
      PrecisionGatedBeliefResidSq tau_prior 0 tau_av 1 tau_wr w_true z_dead_av w_true w_true = 0 := by
    unfold PrecisionGatedBeliefResidSq
    dsimp only
    have h_z :
        (tau_prior * w_true + 0 * tau_av * z_dead_av + 1 * tau_wr * w_true) -
          (tau_prior + 0 * tau_av + 1 * tau_wr) * w_true = 0 := by
      rw [Int.add_mul, Int.add_mul]
      omega
    rw [h_z]
    decide
  have h_bel_dual :
      PrecisionGatedBeliefResidSq tau_prior 0 tau_av 0 tau_wr w_true z_dead_av z_dead_wr w_true = 0 := by
    unfold PrecisionGatedBeliefResidSq
    dsimp only
    have h_z :
        (tau_prior * w_true + 0 * tau_av * z_dead_av + 0 * tau_wr * z_dead_wr) -
          (tau_prior + 0 * tau_av + 0 * tau_wr) * w_true = 0 := by
      rw [Int.add_mul, Int.add_mul]
      omega
    rw [h_z]
    decide
  have h_prec_single : 0 < tau_prior + 0 * tau_av + 1 * tau_wr := by omega
  have h_prec_dual : 0 < tau_prior + 0 * tau_av + 0 * tau_wr := by omega
  have h_static_eq : StaticTemplateBgErrSq 1 b_off x_bg = b_off * b_off := by
    unfold StaticTemplateBgErrSq AffinePixelShift
    dsimp only
    have h1 : (1 * x_bg + b_off) - x_bg = b_off := by omega
    rw [h1]
  have h_static_pos : 0 < StaticTemplateBgErrSq 1 b_off x_bg := by
    rw [h_static_eq]
    exact sq_pos_of_ne_zero_t20 hboff_ne
  have h_aff_equiv := affine_center_surround_equiv_t20 a_gain b_off x_fg x_bg
  have h_aff_bg_zero :
      LocalCenterSurround2 (AffinePixelShift a_gain b_off x_bg) (AffinePixelShift a_gain b_off x_bg) = 0 := by
    rw [affine_center_surround_equiv_t20 a_gain b_off x_bg x_bg]
    unfold LocalCenterSurround2
    have h0 : 2 * x_bg - (x_bg + x_bg) = 0 := by omega
    rw [h0, Int.mul_zero]
  have h_dead_zero : LocalCenterSurround2 x_dead x_dead = 0 := by
    unfold LocalCenterSurround2
    omega
  have h_aff_edge_ne :
      LocalCenterSurround2 (AffinePixelShift a_gain b_off x_fg) (AffinePixelShift a_gain b_off x_bg) ≠ 0 := by
    rw [h_aff_equiv]
    unfold LocalCenterSurround2
    have h_cs : 2 * x_fg - (x_fg + x_bg) = x_fg - x_bg := by omega
    rw [h_cs]
    have h_ag_ne : a_gain ≠ 0 := by omega
    have h_df_ne : x_fg - x_bg ≠ 0 := by omega
    exact Int.mul_ne_zero h_ag_ne h_df_ne
  exact ⟨h_bypass, h_trapped, h_dir_err, h_dir_pos, h_vor, h_vor_err, h_evals,
    h_pool_alias, h_reg_lb, h_reg_pos, h_sp_a, h_sp_b, h_sp_zero,
    h_concat_pos, h_bel_single, h_bel_dual, h_prec_single, h_prec_dual,
    h_static_eq, h_static_pos, h_aff_equiv, h_aff_bg_zero, h_dead_zero, h_aff_edge_ne⟩
