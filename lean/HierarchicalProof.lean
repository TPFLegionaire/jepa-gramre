import HierarchicalStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 14
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_pos_ne_zero {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    have hsign : (-z) * (-z) = z * z := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem sq_mono_nonneg {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) : a * a ≤ b * b := by
  have hb : 0 ≤ b := by omega
  have h1 : a * a ≤ a * b := Int.mul_le_mul_of_nonneg_left hab ha
  have h2 : a * b ≤ b * b := Int.mul_le_mul_of_nonneg_right hab hb
  omega

theorem theorem14_hierarchical_gramian_subgoal_proof :
    Theorem14_HierarchicalGramianSubgoalReachability := by
  intro N side cell_start cell_end
  intro tau_slow s_phys s_bg k_bg bg_shift
  intro y_cand y_wall y_goal x_clear c_leg1 c_leg2
  intro e_end e_goal o_goal
  intro hno_cross htau_pos htau_lt_phys hphys_lt_bg hk_pos hbg_ne
  intro hy_cand_le hy_wall_lt hx_clear_ne hc1_pos hc2_pos he_ne
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold AmbientTopSlowSelectsWorld
    simp only [decide_eq_false_iff_not]
    omega
  · unfold AmbientSlowSubgoalDrift
    exact Int.mul_pos hk_pos (sq_pos_ne_zero hbg_ne)
  · unfold MacroThresholdSelects WorldProjectedSlowScore
    simp only [↓reduceIte, decide_eq_true_eq]
    exact htau_lt_phys
  · unfold MacroThresholdSelects WorldProjectedSlowScore
    simp only [Bool.false_eq_true, ↓reduceIte, decide_eq_false_iff_not]
    omega
  · intro u v hedge
    rcases hedge with ⟨m, hstart, hend⟩
    rw [← hstart, ← hend]
    exact hno_cross m
  · unfold SqDist2D
    have hdy_ne : y_wall - y_goal ≠ 0 := by omega
    have hdy_sq : 0 < (y_wall - y_goal) * (y_wall - y_goal) := sq_pos_ne_zero hdy_ne
    have hz0 : (0 - 0 : Int) * (0 - 0) = 0 := by decide
    omega
  · unfold SqDist2D
    have ha_nonneg : 0 ≤ y_goal - y_wall := by omega
    have hab_le : y_goal - y_wall ≤ y_goal - y_cand := by omega
    have hsq_le : (y_goal - y_wall) * (y_goal - y_wall) ≤ (y_goal - y_cand) * (y_goal - y_cand) :=
      sq_mono_nonneg ha_nonneg hab_le
    have hsym_w : (y_wall - y_goal) * (y_wall - y_goal) = (y_goal - y_wall) * (y_goal - y_wall) := by
      have hn : y_wall - y_goal = -(y_goal - y_wall) := by omega
      rw [hn, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    have hsym_c : (y_cand - y_goal) * (y_cand - y_goal) = (y_goal - y_cand) * (y_goal - y_cand) := by
      have hn : y_cand - y_goal = -(y_goal - y_cand) := by omega
      rw [hn, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    have hz0 : (0 - 0 : Int) * (0 - 0) = 0 := by decide
    omega
  · unfold SqDist2D
    have hx_ne0 : x_clear - 0 ≠ 0 := by omega
    have hx_sq_pos : 0 < (x_clear - 0) * (x_clear - 0) := sq_pos_ne_zero hx_ne0
    have hz0 : (0 - 0 : Int) * (0 - 0) = 0 := by decide
    omega
  · unfold GeodesicCostAtWaypoint GeodesicCostAtDeadEnd
    omega
  · unfold GeodesicCostAtGoal GeodesicCostAtWaypoint
    exact hc2_pos
  · unfold UnmaskedWorldGoalCost
    have he_diff_ne : e_end - e_goal ≠ 0 := by omega
    have he_sq_pos : 0 < (e_end - e_goal) * (e_end - e_goal) := sq_pos_ne_zero he_diff_ne
    have ho_zero : (o_goal - o_goal) * (o_goal - o_goal) = 0 := by simp [Int.sub_self]
    omega
  · unfold ObjectSubspaceGoalCost
    simp [Int.sub_self]
