import json

from .config import ARTIFACT_DIR


def main():
    path = ARTIFACT_DIR / "selection_summary.json"
    print("=== V11 independent adversarial debate ===")
    if not path.exists():
        print("Selection result is not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    for title, key in (
        ("Empirical train payoff matrix", "empirical_train_payoff_matrix"),
        ("Average empirical QRE", "average_empirical_qre"),
        ("Train-selected fixed pair", "train_selected_fixed_pair"),
        ("Train OOF dynamic", "train_oof_dynamic"),
        ("Train OOF checks", "train_oof_checks"),
        ("Validation fixed", "validation_fixed"),
        ("Validation dynamic", "validation_dynamic"),
        ("Validation dynamic minus fixed", "validation_dynamic_minus_fixed"),
        ("Validation checks", "validation_checks"),
        ("Validation regret", "validation_mean_regret"),
    ):
        print(f"\n{title}:")
        print(json.dumps(value[key], indent=2))
    print(f"\nREADY_FOR_TEST_CANDIDATE={value['ready_for_test_candidate']}")
    print("No test job is included. Inspect validation before any test decision.")


if __name__ == "__main__":
    main()
