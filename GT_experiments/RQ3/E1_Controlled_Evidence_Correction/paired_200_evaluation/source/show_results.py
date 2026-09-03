import json

from .config import RESULT_DIR


A3 = {
    "accuracy": 0.8250, "macro_f1": 0.6863,
    "evidence_precision": 0.3954, "evidence_recall": 0.7588,
    "evidence_f1": 0.4845, "fever_joint": 0.5450,
}


def main():
    path = RESULT_DIR / "v8_8_200_summary.json"
    if not path.exists():
        print("V8.8 200-test is not available yet.")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    p = value["full_same_p_only"]
    v86 = value.get("full_v8_6_reference")
    v88 = value["full_test"]
    print("=== Frozen V8.8 stagewise 200-test ===")
    print(f"{'metric':<22} {'A3':>10} {'same P':>10} {'V8.6':>10} {'V8.8':>10} {'V8.8-P':>10}")
    for key in A3:
        old = v86[key] if v86 else float("nan")
        print(
            f"{key:<22} {100*A3[key]:>9.2f}% {100*p[key]:>9.2f}% "
            f"{100*old:>9.2f}% {100*v88[key]:>9.2f}% "
            f"{100*(v88[key]-p[key]):>+9.2f}pp"
        )
    print(f"\nActions: {value['full_action_counts']}")
    print("No test result was used to fit or change this frozen policy.")


if __name__ == "__main__":
    main()
