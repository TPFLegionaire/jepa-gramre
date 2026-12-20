import ContactTransitiveStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 13
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_pos_of_ne_zero {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    have hsign : (-z) * (-z) = z * z := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

theorem theorem13_contact_transitive_and_holonomic_proof :
    Theorem13_ContactTransitiveAndHolonomicImmunity := by
  intro n_free k_contact w_act_int w_contact w_sh w_tv w_wall tau_w
  intro h_ego h_goal h_obj h_sh h_tv h_wall tau_h
  intro o_act o_goal o_play o_sh o_tv o_wall tau_o
  intro f_act f_goal f_obj f_sh f_tv f_wall tau_f
  intro p_act p_goal p_obj p_sh p_tv p_wall tau_p
  intro alpha beta x0 x1 delta_push c_obj v_obj
  intro c_sh delta_light k_null eps_null bg_shift
  intro w_thresh w_obj_int
  intro hw_act hh_ego hw_obj_diluted ho_play hf_obj hp_obj ho_goal
  intro hw_sh hh_sh ho_sh hf_sh
  intro hw_tv ho_tv _hf_tv hp_tv
  intro hw_wall ho_wall hf_wall
  intro halpha_ne hx_ne hpush_ne hc_pos hv_pos hc_sh_ne hdl_ne hk_pos _heps_nonneg heps_lt_bg
  have hsh_regret_pos : 0 < FlippedLightingShadowRegret c_sh delta_light := by
    unfold FlippedLightingShadowRegret
    exact Int.mul_pos (sq_pos_of_ne_zero hc_sh_ne) (sq_pos_of_ne_zero hdl_ne)
  refine ⟨?_, ?_, ?_, ?_, ?_, hsh_regret_pos, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold NaiveIDMControllableKeep
    omega
  · unfold GlobalDatasetKalmanKeep
    intro hcontra
    cases hcontra with
    | inl h1 => omega
    | inr h2 => omega
  · unfold RandomPlayObjectRegret
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hc2 : 0 < c_obj * c_obj := Int.mul_pos hc_pos hc_pos
    exact Int.mul_pos hc2 hv_pos
  · unfold NaiveIDMControllableKeep
    exact hw_sh
  · unfold OneStepSlaveVariationSq HolonomicSlave
    have hdiff_eq : (alpha * x1 + beta) - (alpha * x0 + beta) = alpha * (x1 - x0) := by
      have h1 : (alpha * x1 + beta) - (alpha * x0 + beta) = alpha * x1 - alpha * x0 := by omega
      rw [h1, ← Int.mul_sub]
    rw [hdiff_eq]
    have hdx_ne : x1 - x0 ≠ 0 := by omega
    have hprod_ne : alpha * (x1 - x0) ≠ 0 := Int.mul_ne_zero halpha_ne hdx_ne
    exact sq_pos_of_ne_zero hprod_ne
  · unfold HolonomicEgoResidualSq HolonomicSlave
    simp [Int.sub_self]
  · unfold ClosedLoopTwoLegHolonomy HolonomicSlave
    omega
  · exact sq_pos_of_ne_zero hpush_ne
  · unfold ContactTransitiveKeep
    exact Or.inl ⟨hw_act, hh_ego⟩
  · unfold ContactTransitiveKeep
    exact Or.inr (Or.inl ho_goal)
  · unfold ContactTransitiveKeep
    exact Or.inr (Or.inr ⟨hf_obj, hp_obj⟩)
  · unfold RandomPlayObjectRegret
    rfl
  · unfold ContactTransitiveKeep
    intro hcontra
    cases hcontra with
    | inl h1 =>
      rcases h1 with ⟨_, hh⟩
      omega
    | inr hrest =>
      cases hrest with
      | inl h2 => omega
      | inr h3 =>
        rcases h3 with ⟨hf, _⟩
        omega
  · unfold ContactTransitiveKeep
    intro hcontra
    cases hcontra with
    | inl h1 =>
      rcases h1 with ⟨hw, _⟩
      omega
    | inr hrest =>
      cases hrest with
      | inl h2 => omega
      | inr h3 =>
        rcases h3 with ⟨_, hp⟩
        omega
  · unfold ContactTransitiveKeep
    intro hcontra
    cases hcontra with
    | inl h1 =>
      rcases h1 with ⟨hw, _⟩
      omega
    | inr hrest =>
      cases hrest with
      | inl h2 => omega
      | inr h3 =>
        rcases h3 with ⟨hf, _⟩
        omega
  · unfold CTCPlanningNoise NaiveIDMShadowNoise
    omega
  · unfold CTCPlanningNoise IsotropicSIGRegShadowNoise
    have hdiff_pos : 0 < bg_shift - eps_null := by omega
    have hk_diff_pos : 0 < k_null * (bg_shift - eps_null) := Int.mul_pos hk_pos hdiff_pos
    have hexpand : k_null * (bg_shift - eps_null) = k_null * bg_shift - k_null * eps_null :=
      Int.mul_sub k_null bg_shift eps_null
    omega
