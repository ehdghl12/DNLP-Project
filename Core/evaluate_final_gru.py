"""Compare the baseline and saved models on the Korean PAWS-X test split."""

import hashlib
import json

import torch

from build_vocab import DATA_DIR
from pair_models import (
    HIGH_OVERLAP, load_gru, load_tokenizer, read_pairs,
    tokenize_pairs, tokenizer_digest, word_overlap,
)
from run_experiments import (
    BASELINE_FILE, CHECKPOINT_FILES, MODEL_LABELS, ORDERS, OUTPUT_DIR, THREADS,
    VALIDATION_REPORT, evaluate_predictions, gru_predictions,
)


REPORT = OUTPUT_DIR / "final_gru_comparison.md"
MODEL_DETAILS = {
    "A": ("어절 겹침 기준선", "두 문장의 어절 집합에 대한 Jaccard 유사도"),
    "B": (MODEL_LABELS["B"], "원래 어순을 유지한 BPE 입력"),
    "C": (MODEL_LABELS["C"], "어절을 문자열 순서로 정렬한 BPE 입력"),
}


def evaluate():
    training = json.loads((OUTPUT_DIR / VALIDATION_REPORT).read_text(encoding="utf-8"))["training"]
    baseline = json.loads((OUTPUT_DIR / BASELINE_FILE).read_text(encoding="utf-8"))
    validation_path = DATA_DIR / "validation.tsv"
    test_path = DATA_DIR / "test.tsv"
    validation_pairs = read_pairs(validation_path)
    test_pairs = read_pairs(test_path)
    tokenizer = load_tokenizer()
    digest = tokenizer_digest()
    results = {"A": {"threshold": baseline["threshold"]}}
    models = {}
    for name, order in ORDERS.items():
        model, checkpoint = load_gru(OUTPUT_DIR / CHECKPOINT_FILES[name], digest)
        if checkpoint["model_config"] != training["model"] or checkpoint["word_order"] != order:
            raise ValueError(f"The saved model settings do not match the planned experiment: {name}")
        if len(checkpoint["history"]) != training["epochs"]:
            raise ValueError(f"The saved model training schedule does not match: {name}")
        models[name] = model
        results[name] = {"best_epoch": checkpoint["best_epoch"], "saved_validation": checkpoint["validation"]}

    for split, pairs in (("validation", validation_pairs), ("test", test_pairs)):
        labels = [pair.label for pair in pairs]
        overlaps = [word_overlap(pair.left, pair.right) for pair in pairs]
        examples = tokenize_pairs(tokenizer, pairs)
        baseline_predictions = [int(score >= baseline["threshold"]) for score in overlaps]
        results["A"][split] = evaluate_predictions(labels, overlaps, baseline_predictions)
        for name, order in ORDERS.items():
            predictions = gru_predictions(models[name], examples[order])
            results[name][split] = evaluate_predictions(labels, overlaps, predictions)

    for name, saved in (("A", baseline["validation"]), ("B", results["B"]["saved_validation"]), ("C", results["C"]["saved_validation"])):
        if any(results[name]["validation"][key] != value for key, value in saved.items()):
            raise ValueError(f"Saved validation scores did not reproduce: {name}")

    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    return training, results, test_hash


def make_report(training, results, test_hash):
    validation_count = results["A"]["validation"]["count"]
    test_count = results["A"]["test"]["count"]
    config = training["model"]
    threshold = results["A"]["threshold"]
    test = {name: result["test"] for name, result in results.items()}
    lines = [
        "# ④ 비교 실험 — PAWS-X 한국어 문장 쌍의 어순 효과",
        "",
        f"학습 {training['train_pairs']:,}쌍, 검증 {validation_count:,}쌍, 테스트 {test_count:,}쌍의 분할을 사용했다. "
        f"A의 임계값({threshold:.6f})과 B·C의 체크포인트는 검증 macro-F1을 기준으로 정했다. "
        f"최종 점수는 동일한 테스트 {test_count:,}쌍에서 계산했다.",
        "",
        "## 비교 설정과 결과",
        "",
        f"B와 C는 동일한 BPE 어휘({config['vocab_size']:,}개), 문장 간 토큰 대응을 활용하는 단방향 GRU 구조, 임베딩·은닉 차원"
        f"({config['embedding_dim']}·{config['hidden_dim']}), 드롭아웃({config['dropout']})을 사용했다. "
        f"옵티마이저는 {training['optimizer']}, 학습률은 {training['learning_rate']}, "
        f"배치 크기는 {training['batch_size']}, 시드는 {training['seed']}이고 각각 {training['epochs']}에폭을 학습했다. "
        "두 모델 사이에서 바꾼 요인은 문장 내 어절 순서다. C는 어절 순서만 재배열하고, 각 어절 내부의 BPE 조각 순서는 유지했다.",
        "",
        "| 모델 | 입력 및 설정 | 선택 에폭 | 검증 Accuracy | 검증 macro-F1 | 테스트 Accuracy | 테스트 macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows = [(f"{name} · {label}", detail, results[name]) for name, (label, detail) in MODEL_DETAILS.items()]
    for label, detail, row in rows:
        if row["validation"]["count"] != validation_count or row["test"]["count"] != test_count:
            raise ValueError(f"The evaluation split sizes do not match: {label}")
        scores = [row[split][metric] for split in ("validation", "test") for metric in ("accuracy", "macro_f1")]
        cells = " | ".join(f"{score:.2%}" for score in scores)
        lines.append(f"| {label} | {detail} | {row.get('best_epoch', '—')} | {cells} |")
    lines += [
        "",
        "## 어절이 많이 겹치는 의미 불일치 쌍",
        "",
        f"동일한 테스트에서 어절 집합의 Jaccard 유사도가 {HIGH_OVERLAP:.2f} 이상이고 "
        "정답이 의미 불일치인 문장 쌍을 골라, 의미 불일치로 맞힌 수를 집계했다.",
        "",
        "| 모델 | 정답 수 / 전체 |",
        "|---|---:|",
    ]
    for name, scores in test.items():
        subset = scores["high_overlap_negative_pairs"]
        lines.append(f"| {name} · {MODEL_DETAILS[name][0]} | {subset['correct']} / {subset['count']} |")
    lines += [
        "",
        f"테스트에서 B−C 차이는 Accuracy {(test['B']['accuracy'] - test['C']['accuracy']) * 100:+.2f}%p, "
        f"macro-F1 {(test['B']['macro_f1'] - test['C']['macro_f1']) * 100:+.2f}%p였다. "
        "고겹침 집계는 이 기준에 해당하는 의미 불일치 사례에 한정된다.",
        "",
        f"재현용 테스트 파일 SHA-256 `{test_hash}`",
        "",
    ]
    return "\n".join(lines)


def main():
    torch.set_num_threads(THREADS)
    training, results, test_hash = evaluate()
    report = make_report(training, results, test_hash)
    REPORT.write_text(report, encoding="utf-8")
    (OUTPUT_DIR / "evaluation_results.json").write_text(
        json.dumps({"test_sha256": test_hash, "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
