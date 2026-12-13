# Assignment 02: KNN on CIFAR-10

CIFAR-10에서 KNN을 구현하고 k와 거리 함수에 따른 분류 성능을 비교했습니다. SciPy로 거리를 계산하고, 이웃 선택과 다수결은 직접 구현했습니다.

## 실험 설정

- 학습 데이터: 전체 50,000장 중 클래스당 500장씩 총 5,000장
- 테스트 데이터: 공식 테스트 데이터 10,000장 전체
- 전처리: 이미지를 3,072차원 벡터로 펼친 후 픽셀 값을 255로 나눔
- k: 1, 3, 5, 7, 9, 15
- 거리 함수: Manhattan(cityblock), Euclidean, cosine
- 검증: Stratified 5-fold cross-validation, random seed 42
- 선택 기준: 평균 검증 정확도. 테스트 데이터는 설정 선택에 사용하지 않음

## 저장된 실행 결과

선택된 설정은 Manhattan 거리, k = 9입니다.

| 지표 | 값 |
| --- | --- |
| 평균 검증 정확도 | 30.66% |
| 테스트 정확도 | 31.27% |
| Macro precision | 0.3911 |
| Macro recall | 0.3127 |
| Macro F1-score | 0.2958 |

이는 학습 데이터 5,000장으로 얻은 결과이며 전체 학습 데이터 50,000장을 사용한 결과가 아닙니다. 상세 비교와 혼동 행렬은 [노트북](KNN_CIFAR10.ipynb)에 포함되어 있습니다.

## 실행 방법

1. Python 환경에서 필요한 패키지를 설치합니다.

   ```bash
   pip install -r requirements.txt
   ```

2. [CIFAR-10 공식 페이지](https://www.cs.toronto.edu/~kriz/cifar.html)에서 CIFAR-10 Python version을 다운로드합니다.
3. `cifar-10-python.tar.gz` 또는 압축 해제한 `cifar-10-batches-py` 폴더를 이 노트북과 같은 폴더에 둡니다.
4. 이 폴더에서 Jupyter를 실행하고 노트북 셀을 위에서부터 순서대로 실행합니다.

   ```bash
   jupyter notebook KNN_CIFAR10.ipynb
   ```

저장된 노트북에는 기존 실행 결과가 포함되어 있습니다. 전체 학습 데이터를 쓰려면 `TRAIN_SIZE = 50000`으로 변경하고 다시 실행합니다. 이 경우 실행 시간과 메모리 사용량이 늘어납니다.

## 참고

Alex Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*.
