import json

from .config import RESULT_DIR


HISTORICAL_A3 = {
    "accuracy": 0.8250, "macro_f1": 0.6863,
    "evidence_precision": 0.3954, "evidence_recall": 0.7588,
    "evidence_f1": 0.4845, "fever_joint": 0.5450,
}


def main():
    path = RESULT_DIR / "v8_6_200_summary.json"
    if not path.exists():
        print("V8.6 200-test is not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    dynamic, p_only = value["full_test"], value["full_same_p_only"]
    print("=== V8.6 validation-approved dynamic 200-test ===")
    print(f"{'metric':<22} {'A3':>10} {'same P':>10} {'V8.6':>10} {'V8.6-P':>10}")
    for key in HISTORICAL_A3:
        print(
            f"{key:<22} {100*HISTORICAL_A3[key]:>9.2f}% "
            f"{100*p_only[key]:>9.2f}% {100*dynamic[key]:>9.2f}% "
            f"{100*(dynamic[key]-p_only[key]):>+9.2f}pp"
        )
    print(f"\nActions: {value['full_action_counts']}")
    print("The policy passed OOF/validation, but this reused test is stagewise diagnostic.")


if __name__ == "__main__":
    main()
