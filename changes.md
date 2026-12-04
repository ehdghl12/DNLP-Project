# 구현·수정 내역

## 1. 프로젝트에서 구현·수정한 부분

- **데이터 전처리** — `prepare_data.py`에서 PAWS-X 한국어 데이터의 문장을 정규화하고, 비어 있는 문장과 중복 문장 쌍을 제거했습니다. 학습·검증·테스트 분할을 TSV 파일로 저장합니다.
- **어휘 구축** — `build_vocab.py`와 `build_subword_vocab.py`에서 학습 데이터만 사용해 띄어쓰기 기반 어휘와 BPE 토크나이저를 만들었습니다. 토큰 ID와 검증 데이터의 미등록어 비율을 기록했습니다.
- **모델과 비교 실험** — `run_experiments.py`에서 어절 집합의 Jaccard 유사도를 사용하는 Baseline A와 두 GRU 모델을 다룹니다. GRU-B는 원래 어순을 유지하고, GRU-C는 각 문장의 어절을 문자열 순서로 정렬합니다. 두 GRU에는 같은 모델 구조와 BPE 어휘, 학습 조건을 적용했습니다.
- **평가와 새 입력 예측** — `evaluate_final_gru.py`에서 저장된 모델의 Accuracy와 Macro-F1을 비교했습니다. `predict_new_pairs.py`에서 새 문장 쌍 5개의 예측 결과를 저장하고, 테스트 오답 10개를 따로 분석했습니다.

## 2. 사용한 외부 데이터와 라이브러리

| 자료 또는 도구 | 사용한 부분 |
|---|---|
| [Google Research PAWS-X](https://github.com/google-research-datasets/paws/tree/master/pawsx), [Hugging Face 한국어 데이터](https://huggingface.co/datasets/google-research-datasets/paws-x/tree/main/ko) | 한국어 문장 쌍과 정답 라벨을 사용했습니다. |
| [PyTorch](https://pytorch.org/) | GRU, 임베딩, 모델 학습과 체크포인트 저장·불러오기에 사용했습니다. |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) | BPE 학습과 토큰 ID 변환에 사용했습니다. |
| [Apache Arrow / PyArrow](https://arrow.apache.org/) | 원본 Parquet 데이터를 읽는 데 사용했습니다. |

## 3. AI 사용 내역

- ChatGPT(Codex)를 사용해 전처리, 어휘 구축, 모델 학습·평가·예측 코드를 작성하고 수정했습니다.
- 모델 이름과 학습 명령을 정리하고, 저장된 가중치로 평가 수치와 새 입력 5개의 예측을 다시 확인하는 데 AI를 사용했습니다.
- 보고서의 오류 분석 문장, README와 이 변경 내역의 초안을 다듬고, README에 넣은 성능 선그래프를 만드는 데 AI를 사용했습니다.
- 과제 주제, 원래 어순과 정렬 어순의 비교 조건, 제출할 모델과 파일의 범위는 작성자가 결정했습니다. 시연용 문장 쌍의 예시를 작성하고 최종 입력을 선택했습니다.
