"""V11.6 contribution payoff with an explicit final protocol penalty."""

from game_theory_experiments_v11_6_conditional_adversary.payoffs import (
    materialise_v116,
)

from . import SCHEMA_VERSION
from .config import PROTOCOL_INVALID_PENALTY


def materialise_v1162(source, adversary, defense=None, passes=None, winner=None, gate=None):
    output = materialise_v116(
        source, adversary, defense=defense, passes=passes,
        winner=winner, gate=gate,
    )
    output["schema_version"] = SCHEMA_VERSION
    output["rollout_id"] = (
        f"v11.6.2:{source.get('split', 'unknown')}:{int(source['index'])}:"
        f"{source['p_action']}:{adversary['strategy']}"
    )
    penalty = PROTOCOL_INVALID_PENALTY if adversary.get("protocol_fallback") else 0.0
    output["payoffs"]["features"]["protocol_invalid_penalty"] = penalty
    if penalty:
        output["payoffs"]["a_local"] -= penalty
        output["payoffs"]["adversary_utility"] -= penalty
        output["payoffs"]["joint_utility"] -= penalty / 2.0
    output["outcome"]["events"].update({
        "a_response_derived_from_label_relation": True,
        "a_retry_called": bool(adversary.get("retry_called")),
        "a_protocol_safe_fallback": bool(adversary.get("protocol_fallback")),
    })
    return output
