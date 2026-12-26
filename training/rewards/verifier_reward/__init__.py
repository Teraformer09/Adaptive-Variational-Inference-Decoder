"""Five-stage verifier-driven sparse reward system for AVID R2D2."""
from training.rewards.verifier_reward.graph_topology import (
    build_initial_verifier_graph,
    normalize_directed_adjacency,
)
from training.rewards.verifier_reward.layer1_evidence import EvidenceEncoder, RobustFeatureNormalizer
from training.rewards.verifier_reward.layer2_typed_graph import (
    TypedMessagePassingBlock,
    TypedVerifierGraphEncoder,
)
from training.rewards.verifier_reward.layer3_agreement import CrossVerifierAgreement
from training.rewards.verifier_reward.layer4_temporal import TemporalRegimeAggregator
from training.rewards.verifier_reward.layer5_reward_head import BoundedPotentialAndEventHead
from training.rewards.verifier_reward.processor import FiveStageVerifierRewardProcessor
from training.rewards.verifier_reward.schema import (
    CANONICAL_REGIMES,
    FEATURE_DIM,
    FEATURE_INDEX,
    FEATURE_NAMES,
    NODE_NAMES,
    NUM_NODES,
    NUM_RELATIONS,
    REJECTED_TRUTH_KEYS,
    RELATIONS,
    VerifierObservation,
    assert_no_truth_leak,
    build_operational_verifier_obs,
)

__all__ = [
    "BoundedPotentialAndEventHead",
    "CANONICAL_REGIMES",
    "CrossVerifierAgreement",
    "EvidenceEncoder",
    "FEATURE_DIM",
    "FEATURE_INDEX",
    "FEATURE_NAMES",
    "FiveStageVerifierRewardProcessor",
    "NODE_NAMES",
    "NUM_NODES",
    "NUM_RELATIONS",
    "REJECTED_TRUTH_KEYS",
    "RELATIONS",
    "RobustFeatureNormalizer",
    "TemporalRegimeAggregator",
    "TypedMessagePassingBlock",
    "TypedVerifierGraphEncoder",
    "VerifierObservation",
    "assert_no_truth_leak",
    "build_initial_verifier_graph",
    "build_operational_verifier_obs",
    "normalize_directed_adjacency",
]
