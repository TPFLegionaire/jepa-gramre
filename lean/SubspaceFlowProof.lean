import SubspaceFlowStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 9
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

theorem sq_pos_of_ne_zero_int (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  by_cases hpos : 0 < x
  · exact Int.mul_pos hpos hpos
  · have hneg : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    have hsign : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [hsign] at hmul
    exact hmul

theorem symmetric_quad_decomp_int (u d : Int) :
    (u - d) * (u - d) + (u + d) * (u + d) = 2 * (u * u) + 2 * (d * d) := by
  have h1 : (u - d) * (u - d) = u * u - u * d - d * u + d * d := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have h2 : (u + d) * (u + d) = u * u + u * d + d * u + d * d := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  omega

theorem theorem9_gramian_subspace_flow_proof : Theorem9_GramianSubspaceFlowBifurcation := by
  intro z_hat z0 delta sign d_ctrl K_null e_flow v_null eps_null hdelta hK heflow heps
  have hdecomp :
      SymmetricBifurcationL2Risk z_hat z0 delta =
        2 * ((z_hat - z0) * (z_hat - z0)) + 2 * (delta * delta) := by
    unfold SymmetricBifurcationL2Risk
    have hleft : z_hat - (z0 + delta) = (z_hat - z0) - delta := by omega
    have hright : z_hat - (z0 - delta) = (z_hat - z0) + delta := by omega
    rw [hleft, hright]
    exact symmetric_quad_decomp_int (z_hat - z0) delta
  have hdecomp0 :
      SymmetricBifurcationL2Risk z0 z0 delta = 2 * (delta * delta) := by
    unfold SymmetricBifurcationL2Risk
    have hl0 : z0 - (z0 + delta) = 0 - delta := by omega
    have hr0 : z0 - (z0 - delta) = 0 + delta := by omega
    rw [hl0, hr0]
    have hq0 := symmetric_quad_decomp_int 0 delta
    omega
  refine ⟨hdecomp, ?_, ?_, ?_, ?_⟩
  · intro hne
    have hdiff_ne : z_hat - z0 ≠ 0 := by omega
    have hsq_u : 0 < (z_hat - z0) * (z_hat - z0) := sq_pos_of_ne_zero_int (z_hat - z0) hdiff_ne
    rw [hdecomp, hdecomp0]
    omega
  · have hsq_d : 0 < delta * delta := sq_pos_of_ne_zero_int delta hdelta
    rw [hdecomp0]
    omega
  · unfold ModeResolvedFlowBranchError
    simp [Int.sub_self]
  · unfold GramianSubspaceFlowError AmbientLatentFlowError
    have hgap : 0 < (v_null + e_flow) - eps_null := by omega
    have hprod : 0 < K_null * ((v_null + e_flow) - eps_null) := Int.mul_pos hK hgap
    have hexp :
        K_null * ((v_null + e_flow) - eps_null) =
          K_null * (v_null + e_flow) - K_null * eps_null :=
      Int.mul_sub K_null (v_null + e_flow) eps_null
    rw [hexp] at hprod
    omega
