import Lake
open Lake DSL

package «jepa_gramreg_formal» where
  leanOptions := #[⟨`warningAsError, true⟩]

@[default_target]
lean_lib «ProblemStatement» where

@[default_target]
lean_lib «Proof» where

@[default_target]
lean_lib «DriftStatement» where

@[default_target]
lean_lib «DriftProof» where

@[default_target]
lean_lib «AtlasStatement» where

@[default_target]
lean_lib «AtlasProof» where

@[default_target]
lean_lib «ChenEscapeStatement» where

@[default_target]
lean_lib «ChenEscapeProof» where

@[default_target]
lean_lib «SubspaceFlowStatement» where

@[default_target]
lean_lib «SubspaceFlowProof» where

@[default_target]
lean_lib «CuriosityStatement» where

@[default_target]
lean_lib «CuriosityProof» where

@[default_target]
lean_lib «AutoRankStatement» where

@[default_target]
lean_lib «AutoRankProof» where

@[default_target]
lean_lib «KalmanStatement» where

@[default_target]
lean_lib «KalmanProof» where

@[default_target]
lean_lib «ContactTransitiveStatement» where

@[default_target]
lean_lib «ContactTransitiveProof» where

@[default_target]
lean_lib «HierarchicalStatement» where

@[default_target]
lean_lib «HierarchicalProof» where

@[default_target]
lean_lib «OcclusionBeliefStatement» where

@[default_target]
lean_lib «OcclusionBeliefProof» where

@[default_target]
lean_lib «StereoBeliefStatement» where

@[default_target]
lean_lib «StereoBeliefProof» where

@[default_target]
lean_lib «MultiTaskSim2WildStatement» where

@[default_target]
lean_lib «MultiTaskSim2WildProof» where

@[default_target]
lean_lib «LiveFlowPragSurgeryStatement» where

@[default_target]
lean_lib «LiveFlowPragSurgeryProof» where

@[default_target]
lean_lib «ReflowCausalQuenchStatement» where

@[default_target]
lean_lib «ReflowCausalQuenchProof» where

@[default_target]
lean_lib «HierarchicalReflowDinoBeliefStatement» where

@[default_target]
lean_lib «HierarchicalReflowDinoBeliefProof» where

@[default_target]
lean_lib «OrientationMomentsConsensusReflowAndCrossAttnStatement» where

@[default_target]
lean_lib «OrientationMomentsConsensusReflowAndCrossAttnProof» where
