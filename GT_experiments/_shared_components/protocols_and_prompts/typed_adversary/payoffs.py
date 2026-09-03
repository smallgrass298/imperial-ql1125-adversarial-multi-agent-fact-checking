"""Reuse realised-contribution payoff and mark typed A certificates."""

from game_theory_experiments_v11_6_2_derived_response.payoffs import materialise_v1162

from . import SCHEMA_VERSION


def materialise_v117(source, adversary, defense=None, passes=None, winner=None, gate=None):
    output = materialise_v1162(
        source, adversary, defense=defense, passes=passes, winner=winner, gate=gate,
    )
    output["schema_version"] = SCHEMA_VERSION
    output["rollout_id"] = (
        f"v11.7:{source.get('split', 'unknown')}:{int(source['index'])}:"
        f"{source['p_action']}:{adversary['strategy']}"
    )
    output["outcome"]["events"].update({
        "typed_a_strategy": True,
        "typed_a_certificate_valid": bool(adversary.get("typed_certificate_valid")),
        "a_factual_and_boundary_roles_are_exclusive": True,
    })
    return output
