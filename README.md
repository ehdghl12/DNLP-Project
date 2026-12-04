# PAWS-X 한국어 문장 쌍의 의미 일치 판별에서 어순이 GRU 성능에 미치는 영향

두 한국어 문장의 의미가 같은지 판별하는 딥러닝 자연어처리 과제다. 어절이 비슷한 문장 쌍에서 원래 어순이 GRU의 분류 성능에 어떤 영향을 주는지 평가했다. 라벨 `1`은 의미 일치, `0`은 의미 불일치다.

| 모델 | 입력 및 판단 방식 |
|---|---|
| Baseline A | 두 문장의 어절 집합 간 Jaccard 유사도로 판정 |
| GRU-B+ | 원래 어순을 유지한 BPE 입력과 문장 간 토큰 대응을 활용하는 GRU |
| GRU-C+ | 같은 BPE 어휘와 GRU 구조를 사용하고, 각 문장의 어절을 문자열 순서로 정렬 |

두 GRU 모델은 시드 `42`로 각각 6에폭을 학습했다. Baseline A의 판정 임계값과 두 GRU의 체크포인트는 검증 데이터의 Macro-F1으로 선택했다. 모델 설정과 실행 순서는 [experiment_config.json](experiment_config.json)에 기록했다.

## 1. 설치

아래 명령은 macOS 또는 Linux의 셸에서 이 저장소의 최상위 폴더를 기준으로 실행한다. 결과 재현에 사용한 Python 버전은 **3.9.10**이다.

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. 데이터 다운로드 및 전처리

PAWS-X의 한국어 분할(`ko`)을 사용했다. 출처는 [PAWS-X 공식 저장소](https://github.com/google-research-datasets/paws/tree/master/pawsx)와 [Hugging Face 한국어 데이터](https://huggingface.co/datasets/google-research-datasets/paws-x/tree/main/ko)다.

```sh
mkdir -p paws-x-ko
base="https://huggingface.co/datasets/google-research-datasets/paws-x/resolve/main/ko"
for split in train validation test; do
  name="${split}-00000-of-00001.parquet"
  curl -fL "$base/$name" -o "paws-x-ko/$name" || exit 1
done
python prepare_data.py
```

전처리 결과는 `paws-x-ko/processed/`에 저장된다. 정제 후 학습 46,972쌍, 검증 1,939쌍, 테스트 1,969쌍을 사용했다.

## 3. 어휘 구축, 학습, 평가

```sh
python build_vocab.py
python build_subword_vocab.py
python run_experiments.py train
python run_gru_improvement.py train
python evaluate_final_gru.py
```

- `build_vocab.py`는 띄어쓰기 기반 [vocab.json](vocab.json)을, `build_subword_vocab.py`는 최종 GRU용 [subword_tokenizer.json](subword_tokenizer.json)을 생성한다. 두 어휘 모두 학습 분할에서 구축한다.
- `run_experiments.py train`은 Baseline A의 임계값을 저장하고 기본 GRU를 학습한다. 이어서 `run_gru_improvement.py train`이 최종 GRU-B+와 GRU-C+를 학습한다.
- 최종 체크포인트는 `model_results/gru_b_improved.pt`와 `model_results/gru_c_improved.pt`에 생성된다. `evaluate_final_gru.py`가 저장된 모델을 불러와 [주 실험 비교표](model_results/final_gru_comparison.md)를 갱신한다.

## 4. 새 문장 쌍 예측

직접 만든 [입력 5쌍](paws-x-ko/new_input_pairs.tsv)을 Baseline A, GRU-B+, GRU-C+로 예측하고 실행 결과를 저장한다.

```sh
python predict_new_pairs.py > model_results/new_input_predictions.tsv
```

문장 한 쌍을 직접 입력할 수도 있다.

```sh
python run_experiments.py predict '학교는 늦은 밤에 문을 닫는다.' '늦은 밤, 학교는 문을 닫는다.' --model A
python run_gru_improvement.py predict '학교는 늦은 밤에 문을 닫는다.' '늦은 밤, 학교는 문을 닫는다.'
```

## 5. 주요 결과

동일한 테스트 문장 쌍 1,969개에서 평가했다.

| 모델 | Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline A | 54.85% | 49.44% |
| GRU-B+ | **61.40%** | **58.82%** |
| GRU-C+ | 56.58% | 51.76% |

원래 어순을 유지한 GRU-B+는 어절을 정렬한 GRU-C+보다 Accuracy가 4.82%p, Macro-F1이 7.06%p 높았다. 어절 겹침이 높은 의미 불일치 24쌍 중 GRU-B+는 12쌍을 맞혔고, Baseline A와 GRU-C+는 각각 0쌍을 맞혔다.

- [상세 평가 결과와 혼동 행렬](model_results/evaluation_results.json)
- [테스트 오답 10개 분석](model_results/error_analysis.md)
- [새 입력 5개의 예측 결과](model_results/new_input_predictions.tsv)
