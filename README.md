# Human Activity Recognition using DNN

스마트폰 관성 센서 데이터와 DNN을 활용한 일상 행동 분류

## 1. 프로젝트 개요

- **프로젝트 유형:** 개인 프로젝트
- **개발 환경:** Python, PyTorch, Google Colab
- **최종 테스트 정확도:** 94.44%

스마트폰의 가속도 및 자이로스코프 센서에서 추출한 특징을 활용하여 사용자의 일상 행동을 분류하는 DNN 모델을 구현하였다.

지도학습 기반의 다중 클래스 분류 문제로 접근하였으며, 모델 학습부터 성능 평가, 오분류 원인 분석까지 수행하였다.

## 2. 데이터셋

UCI Machine Learning Repository에서 제공하는 Human Activity Recognition Dataset을 사용하였다.

30명의 참가자가 스마트폰을 착용한 상태에서 수행한 일상 행동을 기반으로 수집된 데이터로, 각 샘플은 561개의 수치형 특징으로 구성된다.

| 구분 | 내용 |
|---|---|
| 전체 데이터 | 10,299개 |
| 입력 특징 | 561개 |
| 분류 클래스 | 6개 |
| 학습 데이터 | 5,551개 |
| 검증 데이터 | 1,801개 |
| 테스트 데이터 | 2,947개 |

### Classification Classes

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

### 데이터 분할

동일한 참가자의 데이터가 학습 및 검증 데이터에 동시에 포함될 경우 모델의 일반화 성능이 과대평가될 수 있다.

이를 방지하기 위해 `GroupShuffleSplit`을 적용하여 참가자 ID를 기준으로 학습 및 검증 데이터를 분리하였다. 별도로 제공된 테스트 데이터는 최종 성능 평가에만 사용하였다.

Dataset: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

## 3. 모델 구조

센서 신호에서 추출된 수치형 특징 간 비선형 관계를 학습하기 위해 Fully Connected Neural Network 기반의 DNN을 구현하였다.

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 561 | - |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output Layer | 6 | Logits |

## 4. 학습 조건

| Hyperparameter | Value |
|---|---|
| Loss Function | Cross-Entropy Loss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Epochs | 30 |
| Random Seed | 42 |

PyTorch를 활용하여 순전파, 손실 계산, 역전파 및 파라미터 업데이트 과정을 구현하였다.

각 Epoch에서 학습 및 검증 데이터의 Loss와 Accuracy를 기록하여 모델의 학습 과정과 과적합 가능성을 분석하였다.

## 5. 실험 결과

### Test Performance

| 평가 항목 | 결과 |
|---|---:|
| Test Samples | 2,947 |
| Correct Predictions | 2,783 |
| Incorrect Predictions | 164 |
| **Test Accuracy** | **94.44%** |

### 학습 결과 분석

- 학습 정확도는 약 98%까지 상승하였다.
- 검증 정확도는 약 94~97% 수준에서 유지되었다.
- 학습 손실은 지속적으로 감소하였으나 검증 손실은 일정 수준에서 변동하여 과적합 가능성을 확인하였다.

### 오분류 분석

Confusion Matrix를 활용하여 행동별 오분류 경향을 분석하였다.

| 실제 행동 | 예측 행동 | 오분류 건수 |
|---|---|---:|
| Sitting | Standing | 58 |
| Standing | Sitting | 25 |

전체 오분류 164건 중 83건(약 50.6%)이 Sitting과 Standing 사이에서 발생하였다.

움직임이 적은 정적 행동의 경우 센서 특징이 유사하게 나타나 모델이 두 행동을 구분하기 어려웠을 가능성이 있다고 판단하였다.

## 6. 주요 구현 내용

- UCI HAR 데이터셋 자동 다운로드 및 로드
- 참가자 ID 기반 학습·검증 데이터 분할
- PyTorch 기반 DNN 모델 구현
- Mini-batch 기반 모델 학습 및 검증
- Loss 및 Accuracy 변화 시각화
- Classification Report 및 Confusion Matrix를 활용한 성능 평가
- Softmax를 활용한 개별 테스트 샘플 추론

## 7. 한계 및 개선 방향

- Dropout, Weight Decay 등을 활용한 과적합 완화
- 정적 행동을 구분하는 주요 센서 특징 분석
- 은닉층 구조 및 하이퍼파라미터 조정을 통한 분류 성능 개선
- 원본 시계열 센서 데이터를 활용한 모델과의 성능 비교

## 9. 사용 기술

`Python` `PyTorch` `NumPy` `Scikit-learn` `Matplotlib` `Seaborn` `Deep Learning` `DNN`
