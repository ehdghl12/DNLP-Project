# The Effect of Word Order on GRU Performance in Korean Paraphrase Identification Using PAWS-X
> PAWS-X 한국어 문장 쌍의 의미 일치 판별에서 어순이 GRU 성능에 미치는 영향

## 
본 프로젝트는 어절이 비슷한 문장 쌍에서 원래 어순이 GRU의 분류 성능에 어떤 영향을 주는지에 대해 연구하였습니다.
비교 모델은 다음과 같습니다.
* Baseline A | 두 문장의 어절 집합 간 Jaccard 유사도로 판정 
* GRU-B | 원래 어순을 유지한 BPE 입력과 문장 간 토큰 대응을 활용하는 GRU 
* GRU-C | 같은 BPE 어휘와 GRU 구조를 사용하고, 각 문장의 어절을 문자열 순서로 정렬 

두 GRU 모델은 시드 `42`로 각각 6에폭을 학습했습니다. Baseline A의 판정 임계값과 두 GRU의 체크포인트는 검증 데이터의 Macro-F1을 기준으로 선택했습니다. 모델 설정과 실행 순서는 [experiment_config.json](experiment_config.json)에 기록했습니다.

## 2. 사용한 데이터세트, 다운로드 방법

PAWS-X의 한국어 분할(`ko`)을 사용했습니다. 출처는 [PAWS-X 공식 저장소](https://github.com/google-research-datasets/paws/tree/master/pawsx)와 [Hugging Face 한국어 데이터](https://huggingface.co/datasets/google-research-datasets/paws-x/tree/main/ko)입니다.

```sh
mkdir -p paws-x-ko
base="https://huggingface.co/datasets/google-research-datasets/paws-x/resolve/main/ko"
for split in train validation test; do
  name="${split}-00000-of-00001.parquet"
  curl -fL "$base/$name" -o "paws-x-ko/$name" || exit 1
done
```

정제 후 학습 46,972쌍, 검증 1,939쌍, 테스트 1,969쌍을 사용했습니다.

## 3. 설치 및 실행 명령어

### 환경 설치

아래 명령은 macOS 또는 Linux의 셸에서 이 저장소의 최상위 폴더에서 실행하시면 됩니다. 결과 재현에 사용한 Python 버전은 **3.9.10**입니다.

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 전처리, 어휘 구축, 학습 및 평가

```sh
python prepare_data.py
python build_vocab.py
python build_subword_vocab.py
python run_experiments.py train
python evaluate_final_gru.py
```

- `prepare_data.py`는 원본을 정제하여 `paws-x-ko/processed/`에 학습·검증·테스트 데이터를 저장합니다.
- `build_vocab.py`는 띄어쓰기 기반 [vocab.json](vocab.json)을, `build_subword_vocab.py`는 최종 GRU용 [subword_tokenizer.json](subword_tokenizer.json)을 생성합니다. 두 어휘 모두 학습 분할에서 구축합니다.
- `run_experiments.py train`은 Baseline A의 임계값을 저장하고 GRU-B와 GRU-C를 학습합니다.
- 최종 체크포인트는 `model_results/gru_b.pt`와 `model_results/gru_c.pt`에 생성됩니다. `evaluate_final_gru.py`가 저장된 모델을 불러와 [주 실험 비교표](model_results/final_gru_comparison.md)를 갱신합니다.

### 새 문장 쌍 예측

직접 만든 [입력 5쌍](paws-x-ko/new_input_pairs.tsv)을 Baseline A, GRU-B, GRU-C로 예측하고 실행 결과를 저장합니다.

```sh
python predict_new_pairs.py > model_results/new_input_predictions.tsv
```

문장 한 쌍을 직접 입력하실 수도 있습니다.

```sh
python run_experiments.py predict '학교는 늦은 밤에 문을 닫는다.' '늦은 밤, 학교는 문을 닫는다.' --model all
```

## 4. 주요 결과

동일한 테스트 문장 쌍 1,969개에서 평가했습니다.

| 모델 | Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline A | 54.85% | 49.44% |
| GRU-B | **61.40%** | **58.82%** |
| GRU-C | 56.58% | 51.76% |

원래 어순을 유지한 GRU-B는 어절을 정렬한 GRU-C보다 Accuracy가 4.82%p, Macro-F1이 7.06%p 높았습니다. 어절 겹침이 높은 의미 불일치 24쌍 중 GRU-B는 12쌍을 맞혔고, Baseline A와 GRU-C는 각각 0쌍을 맞혔습니다.

- [상세 평가 결과와 혼동 행렬](model_results/evaluation_results.json)
- [테스트 오답 10개 분석](model_results/error_analysis.md)
- [새 입력 5개의 예측 결과](model_results/new_input_predictions.tsv)
