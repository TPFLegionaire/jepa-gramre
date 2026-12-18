import ChenEscapeStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proofs of Theorems 7 and 8
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

theorem mul_lt_mul_of_pos_right_int
    (a b c : Int) (hab : a < b) (hc : 0 < c) : a * c < b * c := by
  have hdiff : 0 < b - a := by omega
  have hprod : 0 < (b - a) * c := Int.mul_pos hdiff hc
  have hexp : (b - a) * c = b * c - a * c := Int.sub_mul b a c
  rw [hexp] at hprod
  omega

theorem mul_lt_mul_of_pos_left_int
    (k a b : Int) (hk : 0 < k) (hab : a < b) : k * a < k * b := by
  have hdiff : 0 < b - a := by omega
  have hprod : 0 < k * (b - a) := Int.mul_pos hk hdiff
  have hexp : k * (b - a) = k * b - k * a := Int.mul_sub k b a
  rw [hexp] at hprod
  omega

theorem theorem7_persistent_background_escape_proof : Theorem7_PersistentBackgroundEscape := by
  intro r_A r_D v_unit pen_iso lam_gram lam_idm var_u err_u hv hr hgap
  refine ⟨?_, ?_⟩
  · unfold ActionBlindObjective
    have hmul : r_A * v_unit < r_D * v_unit := mul_lt_mul_of_pos_right_int r_A r_D v_unit hr hv
    omega
  · unfold BalancedGramRegControlCost BalancedGramRegBackgroundCost
    have hsub_r : (r_D - r_A) * v_unit = r_D * v_unit - r_A * v_unit :=
      Int.sub_mul r_D r_A v_unit
    have hsub_u : lam_idm * (var_u - err_u) = lam_idm * var_u - lam_idm * err_u :=
      Int.mul_sub lam_idm var_u err_u
    rw [hsub_r, hsub_u] at hgap
    omega

theorem theorem8_multidim_nullspace_clutter_suppression_proof :
    Theorem8_MultiDimNullspaceClutterSuppression := by
  intro K_null ctrl_signal bg_shift eps_shift hK _heps0 hlt hclutter hquench
  refine ⟨hclutter, hquench, ?_⟩
  exact mul_lt_mul_of_pos_left_int K_null eps_shift bg_shift hK hlt
