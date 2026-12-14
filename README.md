Hawk-Eye
==

# Objectives
1. Detect tennis court edges.
2. Detect tennis ball and bounces.
3. (_Ongoing_) Estimate tennis player poses.

# Datasets
- [yastrebksv's dataset](https://github.com/yastrebksv/TennisCourtDetector) for court edge detection.
- [TrackNet](https://arxiv.org/abs/1907.03698) dataset for ball and bounce detection.

# Methods
- **Stacked Hourglass Network** for court and ball detection.
  - Use **focal loss** for heatmap training. (Reference: _Object as Points_, arXiv 2019.)
  - Perform data augmentation to enhance robustness against varying camera angles.
  ![data_augmentation](./assets/tennis_data_augmentation.png)
  - Refining the edge points of a tennis court using image processing.
  ![line](./assets/line_processing.png)
- **Classical court detector** (`hawk_eye/models/court_detector/classical.py`, no learning).
  - White line pixels by a relative local contrast test (robust to shadows) + structure tensor coherence filter.
  - Hough lines, homography hypotheses from 2 horizontal + 2 vertical line pairs, scored by court model overlap and penalized for lines where the court has none (e.g. net tape).
  - Reject physically implausible homographies by recovering the camera (focal length, height, position).
  - Refine the homography by re-fitting court lines to nearby line pixels.
  - Step-by-step walkthrough with intermediate results: [notebooks/classical_court_detection.ipynb](./notebooks/classical_court_detection.ipynb)
- **Catboost** for ball bounce detection.

# 사용법

## 녹화 영상의 카메라 움직임과 장면 전환 분석

한 영상 안에서도 고정, 흔들림, 줌, 편집 전환이 섞일 수 있다. 먼저 구간별로
카메라 움직임과 코트 관측 여부를 진단한다. 기존 코트·공 검출기의 기본 동작은 유지된다.

```bash
.venv/bin/python -m hawk_eye.cli.analyze_camera \
  --video_path data/DemoVideos/0.mp4 --preview
```

`--max_frames 300`으로 처음 300장만 확인할 수 있다. 결과는 기본적으로
`data/outputs/tennis-analysis/camera-v1.3/<실행ID>/`에 저장하며
`--save_dir`로 새 폴더를 지정할 수 있다. 기존 폴더는 덮어쓰지 않는다.

| 결과 파일 | 내용 |
| --- | --- |
| `segments.json` | 같은 장면 안에서 상태가 유지되는 구간. 0부터 시작하며 `start` 포함, `stop` 제외 |
| `frames.json` | 프레임별 컷, 움직임 추정값, 신뢰도, 코트 검사 결과와 최종 판정 이유 |
| `manifest.json` | 입력·코드 해시, FPS, 설정, 상태별 프레임 수 |
| `preview.mp4` | `--preview` 지정 시 생성하는 무음 판정 영상 |

배경 특징점을 앞뒤로 추적하고 공통 이동·회전·확대를 추정한다. 화면 전체의 차이가 커도
정렬이 잘 되면 같은 장면으로 본다. 장면 경계를 넘지 않는 1초 창을 약 0.25초씩
이동하며 전후 관측을 함께 사용한다. `motion_state`는 움직임만, `state`는 코트 증거까지
반영한다. `cut=true`인 프레임부터 새 장면이다.

| 상태 | 해석 |
| --- | --- |
| `STATIC` | 시간 창 안에서 화면 중심 및 주변부의 이동이 작음 |
| `STABILIZABLE` | 배경 이동을 추정할 수 있어 정렬을 시도할 수 있음 |
| `DYNAMIC` | 빠른 이동 또는 정렬이 불안정한 큰 화면 변화 |
| `NON_PLAY` | 움직임을 안정적으로 측정했지만 반복해서 코트 근거가 부족한 구간 |
| `UNCERTAIN` | 짧은 장면, 약한 코트 근거, 추적점 부족 등으로 판단을 유보한 구간 |

`reliable=false`인 프레임의 기본 이동값은 측정에서 제외한다. `dx`, `dy`는
폭 1280px 기준 영상 중심의 프레임 간 이동, `scale`은 확대 비율, `rotation`은 라디안이다.
`step_p90`은 30fps 기준 이동량의 90백분위, `span`은 시간 창 안의 이동 범위 근사치다.
`court=null`은 검사하지 않은 프레임이다. 코트 검사는 장면 시작과 약 1초 간격으로 수행한다.
정합 점수 0.20 이상과 화면 안 기준점 4개 이상을 구도 판정에만 사용한다.
`NON_PLAY`는 잠정 판정이며, 이 분석 결과로 공 추적을 중지하거나 착지 위치를 계산하지 않는다.
시간은 영상 파일의 FPS 기준이므로 가변 프레임률 영상에서는 오차가 생길 수 있다.

[예제 노트북](notebooks/camera_motion.ipynb)에서 합성 장면과 실제 분석 결과를 확인할 수 있다.

## 녹화 영상에서 코트 보정과 플레이 공 추적

같은 원본을 카메라 분석, 코트 보정, 공 후보 생성, 궤적 선택 순으로 처리한다.
각 명령이 출력한 실행 폴더를 다음 단계에 전달한다.

```bash
VIDEO="data/DemoVideos/0.mp4"
CAMERA_RUN=$(.venv/bin/python -m hawk_eye.cli.analyze_camera --video_path "$VIDEO")
COURT_RUN=$(.venv/bin/python -m hawk_eye.cli.calibrate_court \
  --video_path "$VIDEO" --camera_run "$CAMERA_RUN")
CANDIDATE_RUN=$(.venv/bin/python -m hawk_eye.cli.detect_ball_candidates \
  --video_path "$VIDEO" --camera_run "$CAMERA_RUN" --court_run "$COURT_RUN" --preview)
TRACK_RUN=$(.venv/bin/python -m hawk_eye.cli.track_ball \
  --video_path "$VIDEO" --candidate_run "$CANDIDATE_RUN" --preview)
.venv/bin/python -m hawk_eye.cli.refine_track \
  --video_path "$VIDEO" --track_run "$TRACK_RUN" --preview
```

- 코트 보정은 프레임마다 코트 선을 검증한다. 검증을 통과하면 14개 기준점과
  코트 바닥에서 영상으로 가는 변환을 저장한다.
- 공 후보는 앞뒤 한 프레임과 더 먼 시점의 밝기 차이, 노란색과 주변 대비를 조합한다.
  고정 구간에서는 짧은 시간 동안의 이동 일관성을 추가로 평가하고 이동 구간에서는
  배경을 정렬한다. 카메라 분석이 `NON_PLAY`로 분류한 프레임은 비운다.
  나머지 구간에서는 코트 검증에 실패해도 공을 찾는다.
- 기본 결과 폴더는 `data/outputs/tennis-analysis/adaptive-ball-v1/<실행ID>/`이다.
  `frames.json`에 프레임별 원본 픽셀 좌표, 순위 점수, 검출 근거를 최대 10개 남긴다.
  `--top_k`로 개수를 바꾸고 `--workers`로 CPU 작업 수를 지정할 수 있다.
  미리보기의 초록색은 1순위, 주황색은 2순위부터 5순위까지다.
- CUDA에서 `--ball_model_path`로 신뢰하는 Hourglass 체크포인트를 지정하면
  `../../arguments.pkl`의 설정으로 단일 프레임 또는 연속 프레임 모델을 읽는다.
  마지막 출력 히트맵의 국소 최댓값을 후보에 추가한다.

공이 없는 장면에도 후보가 생길 수 있다. 후보 점수는 순위에만 쓰며 기존 공 추적과
바운스 검출의 입력은 바뀌지 않는다. [코트 보정](notebooks/adaptive_court.ipynb)과
[공 후보 비교](notebooks/ball_candidates.ipynb) 노트북에서 실제 장면과 개발 결과를 볼 수 있다.
노트북을 다시 실행하려면 해당 원본, 라벨과 로컬 실행 폴더가 필요하다.

### 녹화 영상에서 플레이 공 한 개 추적하기

`track_ball`은 저장된 공 후보와 카메라 움직임을 읽고 장면 전체에서
한 프레임당 하나의 공 위치를 선택하거나 비워 둔다. 기존 실행 폴더를 옮겼으면
`--camera_run`과 `--court_run`으로 새 위치를 지정한다. 원본 영상과 앞 단계의
입력 해시 및 프레임 순서가 일치해야 한다.

- 기본 출력은 `data/outputs/tennis-analysis/adaptive-track-v1/<실행ID>/`이다.
- `frames.json`의 `position`은 원본 영상 픽셀 좌표이며, 위치를 보류한 경우 null이다.
  `track_id`는 연결된 궤적 번호이고 `rank`는 채택한 후보의 1부터 시작하는 순위다.
- `observed`는 관측 후보를 채택한 위치, `interpolated`는 앞뒤 움직임을 검증한
  짧은 공백의 보간 위치다. `score` 1과 0.75는 각각 두 종류를 구분하는 값이다.
  `missing`, `pre_release`와 `non_play`는 각각 추적 근거 부족, 토스 전 손 동작 추정,
  비경기 판정으로 위치가 없으며 점수는 0이다.
- `--preview`를 주면 관측은 초록색, 보간은 주황색, 최근 궤적은 하늘색으로 표시한다.
  컷이나 정렬 실패를 가로질러 궤적을 연결하지 않는다. 기존 데모와 바운스 검출은
  그대로 유지된다.

[추적 비교 노트북](notebooks/ball_tracking.ipynb)에 같은 후보를 사용한 세 방식의
결과, 서브 준비 동작 사례, 영상 끝에서 놓친 공의 예시가 있다.

### 놓친 공 위치 복원하기

위의 마지막 명령인 `refine_track`은 저장된 Phase 4 결과 중 `missing`인 프레임만
다시 평가한다. 결과는 `data/outputs/tennis-analysis/adaptive-track-v2/<실행ID>/`에
따로 저장한다. 실행 폴더를 옮겼으면 `--candidate_run`, `--court_run`,
`--camera_run`으로 위치를 지정할 수 있다.

- 영상 시작과 끝에서는 실제 후보가 뒷받침하는 범위까지만 추적한다.
- 짧은 공백은 앞뒤 속도를 비교하고, 서로 다른 궤적 사이에 노란색과 움직임이
  일치하는 연속 후보가 하나만 있으면 별도 번호의 궤적으로 기록한다.
- `recovered`는 후보에서 복원한 위치로 미리보기에 초록색으로 표시한다.
  `interpolated`는 보간 위치로 주황색이다.
  `manifest.json`의 `summary.added`에 이번 단계에서 추가한 개수를 구분해 남긴다.

**왜 후보 순위가 낮은 공을 다시 찾을 수 있을까?** Game 2의 Clip 7에서
173번 프레임의 1순위 후보는 앞선 움직임으로 예상한 지점에서 245px 떨어져 있었다.
8순위 후보는 3.6px 떨어져 있어 추적 범위에 들어왔다. 이 후보를 채택한 결과
정답과의 거리는 약 2px였다.

같은 영상의 182–184번과 186–188번은 모두 세 장씩 비어 있었다. 첫 구간은
185번에 후보가 다시 나타나 앞뒤 움직임을 확인하고 보간할 수 있었다.
마지막 구간은 이후 관측이 없어 비워 뒀다.

[복원 비교 노트북](notebooks/track_recovery.ipynb)의 실행 셀 5에서 두 방식을
비교할 수 있다. 셀 6에는 타구 순간에 직선 보간이 빗나간 사례가 있다.

## 통합 분석 방법과 비교 (2026-11-06)

새 classical 실행은 `data/outputs/tennis-analysis/<방법-구성해시>/<실행ID>/`에 저장한다.
코트 단독 평가와 공 단독 평가도 같은 체계에 들어가며, 실행 범위는 별도로 기록한다.
기존 결과는 `data/output_backups/legacy-20261106-153552/outputs/`로 이동했다.
파일별 SHA-256과 경로 대응은 해당 백업의 `inventory.json`에서 확인한다.

- `baseline-v1`: classical 코트 v3 + 시간차 공 후보 v1b + 트랙렛 v1b, 이동 제한 OFF.
- `motion-v1`: 같은 구성에 reachable v3b 이동 제한 ON.
- `configs/methods/classical-fixed-view-v2.json`: 고정 구도용 실험 구성.
  후보 품질 합으로 트랙렛을 평가하고 연결 가능한 경로를 선택한다. 최종 트랙 속도 하한은0이다.
  코트 증거가 약하면 추적만 허용하며 `court_trusted=false`로 기록한다.
  이 상태의 코트를 착지 좌표·속도 계산용 보정으로 사용하면 안 된다.
  기존 `baseline-v1` 및 strict 게이트 기본 동작은 유지한다.
- `configs/methods/*.json`: 구성요소별 알고리즘과 설정. 현재 지원하는 알고리즘만 선택 가능하다.
- 현재 공 후보 생성과 추적은 같은 classical 구현을 사용한다. 설정·버전을 구분해 기록하지만
  임의의 서로 다른 검출기·추적기를 연결하는 인터페이스까지 구현한 것은 아니다.
- 설정을 바꾸면 구성 해시도 달라진다. 같은 구성을 다시 실행하면 실행ID만 달라진다.
- `manifest.json`에 모든 기본값, 실제 적용 구성요소, 입력·라벨·코드 해시를 저장한다.
  실험 당시 설정은 이 파일이 기준이다. 기존 DL 학습·영상 데모는 아직 이 체계와 별도이다.

```bash
# 로컬에서는 기존에 동작 확인한 인터프리터를 사용한다.
scratch/package-venv/bin/python -m hawk_eye.cli.visualize_ball \
  --video_path data/DemoVideos/0.mp4 --method baseline-v1
scratch/package-venv/bin/python -m hawk_eye.cli.visualize_ball \
  --video_path data/DemoVideos/0.mp4 --method motion-v1 --compare_motion

# 고정 구도 실험 v2를 명시적으로 선택한다.
scratch/package-venv/bin/python -m hawk_eye.cli.visualize_ball \
  --video_path data/video_sources/dev/gAKPC2W-7Pc/video.mp4 \
  --method_config configs/methods/classical-fixed-view-v2.json

# 구성 파일 또는 기존 JSON 파라미터 덮어쓰기로 조합을 실험한다.
scratch/package-venv/bin/python -m hawk_eye.cli.visualize_ball \
  --video_path data/DemoVideos/0.mp4 --method_config configs/methods/baseline-v1.json \
  --params '{"diff_threshold":20}'

# 실행 기록을 모아 구성요소별 버전·성능 비교표를 생성한다.
scratch/package-venv/bin/python -m hawk_eye.cli.compare_runs \
  --output data/outputs/COMPARISON.md
```

### 고정 촬영 영상의 정답과 평가

유튜브 원본 영상 ID 단위로 개발용(dev)과 평가용(eval)을 분리한다.
같은 원본의 다른 구간을 양쪽에 넣지 않는다. 다른 촬영 각도는 후속 일반화 검증에 추가한다.
현재 확보한 영상은 실제 휴대폰 사용 여부가 확인된 자료가 아니라 유사 구도의 고정 촬영 후보이다.

수집 도구는 별도 환경에 `requirements-media.txt`를 설치해 실행한다.

```bash
python3 -m venv scratch/media-venv
scratch/media-venv/bin/python -m pip install -r requirements-media.txt
scratch/media-venv/bin/python -m hawk_eye.cli.collect_video \
  --url 'https://www.youtube.com/watch?v=gAKPC2W-7Pc' --split dev --start 60 --duration 20

scratch/package-venv/bin/python -m hawk_eye.cli.prepare_ball_review \
  --video data/video_sources/dev/gAKPC2W-7Pc/video.mp4 \
  --destination data/ball_review/dev/gAKPC2W-7Pc-first3s \
  --source_id gAKPC2W-7Pc --split dev --frames 150
```

동일 목적지가 이미 있으면 수집·정답 준비 도구는 덮어쓰지 않고 거부한다.
`review.html`을 브라우저로 열고 공 중심 클릭 / 공 없음 / 판단 불가를 구분한다.
확대·이전/다음 프레임 확인 후 검토자를 입력하고 JSON을 내려받아 같은 폴더의 `labels.json`으로 저장한다.
미검토·판단 불가 프레임은 분모에서 제외한다. 검토 전 draft에는 정확도 수치를 붙이지 않는다.
미리보기는 고화질 JPEG이고, 평가 입력은 원본 디코딩 프레임을 보존한 PNG이다.

검토 구간이 늘어나면 목록을 갱신해 한 곳에서 연다.

```bash
scratch/package-venv/bin/python -m hawk_eye.cli.review_index
# data/ball_review/index.html 열기
```

새 검토 페이지는 원본 영상 시각을 표시한다. A는 공 없음, U는 판단 불가이며,
“표시 후 다음 프레임으로 이동”을 선택하면 클릭·상태 지정 뒤 자동으로 진행한다.
내보낸 파일명에는 구간의 첫/마지막 프레임이 들어가므로 같은 원본의 여러 구간도 구별된다.
기존 검토 페이지·정답은 유지한다. 목록 상태는 브라우저 임시 저장이 아니라 가져온 labels.json 기준이다.

```bash
scratch/package-venv/bin/python -m hawk_eye.cli.eval_reviewed_ball --split dev --method baseline-v1
scratch/package-venv/bin/python -m hawk_eye.cli.eval_reviewed_ball --split dev --method motion-v1
scratch/package-venv/bin/python -m hawk_eye.cli.compare_runs \
  --baseline <기준실행폴더> --candidate <비교실행폴더> \
  --output data/outputs/COMPARISON.md
```

새 공 위치 지표는 score > 0.5, 영상 폭 1280 기준 거리 < 7px로 판정한다.
정위치, 잘못된 위치, 공이 없는데 표시, 미검출, 올바른 미표시를 따로 센다.
오검출률 = (잘못된 위치 + 공이 없는데 표시) / 전체 검토 프레임,
미검출률 = 미검출 / 전체 검토 프레임이다. 판단 불가·미검토 수는 별도로 표시한다.
기존 TrackNet recall/precision은 별도 지표로 유지한다.
같은 데이터·정답·입력 이미지·평가 규칙에서 오검출률 상대 30% 이상 감소,
미검출률 증가 3%p 이내를 초기 목표로 삼는다. 기준 오검출이 0이면 상대 감소는 판정 불가다.
평가용은 설정 선택에 사용하지 않고, 개발용에서 선택을 마친 뒤 확인한다.

2026-11-09 개발용 단일 영상3초(판단 가능136프레임)에서 무게이트 v1b 대비 고정 구도 v2는
정위치0→48장, 오검출률32.35%→15.44%, 미검출률12.50%→8.82%였다.
독립 검산으로 상대 오검출52.27% 감소·미검출3.68%p 감소를 확인했다.
다만 공 부재 시 오표시는1→21장으로 늘었으며, 평가용·다른 영상에 대한 성능은 미검증이다.
구성요소 분리 실험과 남은 실패는 [개발 평가 기록](./docs/experiments/fixed-view-ball-review.md)에 있다.

2026-11-13에는 개발350장 중 판단 가능한326장을 재검증했다. 기존 무게이트 방법 대비
v2의 오검출률은36.81→13.19%(상대64.17% 감소), 미검출률은12.27→13.50%(1.23%p 증가)였다.
전체 개발 목표는 통과했지만 마지막 구간91장에서는 미검출이2→15장으로 늘어 구간 목표를 실패했다.
13장은 기존 위치 오답이 미검출로 전환된 경우이고, 기존 정위치72장은 유지됐다.
누적 부재 오표시37→42장도 남아 있다. 기존 기본값은 유지한다.

다음 독립 평가에는 모든 기본값까지 명시한 아래 동결 설정을 사용한다.
설정·알고리즘을 추가 조정하지 않고, 다른 원본 영상의 사람이 확인한 정답에서 두 구성을 함께 평가한다.
`labels.json`을 준비한 후 실행하며 `--params` 덮어쓰기를 하지 않는다.

```bash
scratch/package-venv/bin/python -m hawk_eye.cli.eval_reviewed_ball --split eval \
  --method_config configs/frozen/ungated-baseline-v1-20261113.json
scratch/package-venv/bin/python -m hawk_eye.cli.eval_reviewed_ball --split eval \
  --method_config configs/frozen/classical-fixed-view-v2-20261113.json
```

v2 동결 구성 해시는 `3ebc0ad2eff2`, 기준은 `9650227f67a8`이다.
평가에 사용한 검토 페이지는 `data/ball_review/eval/z901inwkva0-first3s/review.html`이다.

2026-11-13 독립 원본 평가에서는 사용자가 주변 여분 공과 구분해 표시한 **플레이 공**을 정답으로 삼았다.
판단 가능한139장(불확실11장 제외)에서 기존 방법은 정위치118/위치오답11/미검출10,
동결 v2는115/9/15였다. 오답률7.91→6.47%(상대18.18% 감소), 미검출률7.19→10.79%(3.60%p 증가)로
사전 목표 두 항목 모두 실패했다. v2는 실험 구성으로 남기고 기존 기본값을 유지한다.
공 없음 라벨은0장이므로 부재 시 오표시 성능은 이 평가로 판단할 수 없다.
이 평가 결과에 맞춘 재조정은 하지 않았으며, 후속 개선에는 새 개발 자료와 별도 미사용 평가 원본이 필요하다.

## 1. 실행 환경 준비

모든 명령은 저장소 루트에서 실행한다. 패키지를 별도로 설치하지 않고
`python -m hawk_eye.cli.<명령>` 형식을 사용한다.

- **Mac / CPU**: classical 코트·공 검출, 평가, 영상 시각화, 노트북.
- **CUDA 머신**: Hourglass 학습·평가와 DL 영상 데모.
- **CatBoost 바운스 학습**: 아래 예시는 CPU를 사용한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python scipy tqdm torch torchvision \
  catboost albumentations pandas scikit-learn matplotlib
python -c "import cv2, torch; print('OpenCV:', cv2.__version__, 'PyTorch:', torch.__version__)"
```

CUDA 머신에서는 먼저 해당 머신의 CUDA 환경에 맞는 PyTorch·torchvision을 준비한다.
위 명령은 의존성 설치 예시이며 버전을 고정한 재현 환경 파일은 아니다.
노트북을 사용할 때는 `python -m pip install ipykernel jupyter`도 실행하고
`.venv/bin/python`을 커널로 선택한다.

현재 로컬 체크아웃의 기존 `.venv`는 인터프리터 경로가 깨져 있다.
패키지 재편 검증에는 별도 `scratch/package-venv`를 사용했다.
기존 환경을 복구하기 전 이 체크아웃에서 명령을 확인하려면
`source scratch/package-venv/bin/activate`로 해당 환경을 사용할 수 있다.

## 2. 데이터와 가중치 준비

데이터와 학습 가중치는 별도로 준비한다. Git에는 포함되지 않는다.

```text
data/
├── TennisCourtDetector/
│   ├── data_train.json
│   ├── data_val.json
│   └── images/<image-id>.png
└── TrackNet/
    └── game10/Clip1/
        ├── Label.csv
        ├── 0000.jpg
        └── ...
model-store/
└── court/<실험명>/
    ├── arguments.pkl
    └── weights/ckpt.pth
```

- 코트: [TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector)의 이미지와 JSON 라벨.
- classical 공 평가·영상 및 바운스 학습: TrackNet의 `game*/Clip*/Label.csv`와 프레임 이미지.
- DL 공 학습·평가: 단일 프레임은 `data_train.pkl` / `data_val.pkl`,
  시퀀스는 `data_train_clip.pkl` / `data_val_clip.pkl`이 추가로 필요하다.
  원본 TrackNet 폴더만으로 이 파일들이 자동 생성되지는 않는다.

```bash
COURT_DATA="./data/TennisCourtDetector"
BALL_DATA="./data/TrackNet"
```

명시한 상대 경로는 현재 작업 디렉터리 기준이다.
`--save_dir`에는 실행마다 새 폴더명을 사용한다.

## 3. 빠른 시작: classical 검출

가중치 없이 실행할 수 있다. 아래 코트 명령은 val 전체를 평가하며,
공 명령은 두 클립만 평가한다.

```bash
# 코트: val 평가 및 실패 이미지만 저장
python -m hawk_eye.cli.eval_court \
  --data_path "${COURT_DATA}" --image_set val --num_workers 8 \
  --save_vis fail --method baseline-v1

# 공: game10 Clip1·Clip6만 평가
python -m hawk_eye.cli.eval_ball \
  --data_path "${BALL_DATA}" --clips game10/Clip1,game10/Clip6 --num_workers 2 \
  --method baseline-v1
```

코트의 `--image_set`은 `train`, `val`, `all` 중 선택한다.
`--save_vis`는 `all`, `fail`, `none`을 지원한다.
공의 `--clips`를 생략하면 game9·game10 전체를 평가한다.
두 평가 모두 `--save_dir`를 생략하면 결과 파일을 저장하지 않고 지표를 출력한다.

## 4. 공 추적 영상 만들기

기본값은 코트가 검출된 장면에서만 공 추적을 허용하는 방식이다.

```bash
# TrackNet 클립
python -m hawk_eye.cli.visualize_ball \
  --data_path "${BALL_DATA}" --clip game10/Clip1 --show_cands

# 일반 영상: 먼저 300프레임으로 확인
python -m hawk_eye.cli.visualize_ball \
  --video_path ./data/DemoVideos/0.mp4 --max_frames 300

# 이동 제한 옵션을 켜고 기본 출력과 좌우 비교
python -m hawk_eye.cli.visualize_ball \
  --video_path ./data/DemoVideos/0.mp4 --max_frames 300 \
  --params '{"motion_prior":true}' --compare_motion
```

`--max_frames`를 생략하면 영상 끝까지 처리한다.
`--clip`과 `--video_path` 중 하나만 지정한다.
`--no_court_gate`는 코트 판정을 끄고,
`--court_interval 1`은 매 프레임 코트를 재검출한다.
기본 재검출 주기는 약 1초이며 장면 전환에서도 다시 확인한다.
`motion_prior`(프레임 간 이동 제한)는 recall 감소가 있어 기본값이 `false`다.
`--compare_motion`은 일반 영상 입력과 `motion_prior=true`를 함께 지정해야 한다.

## 5. DL·바운스 모델 학습

실험마다 새 `--save_root`를 사용한다. 학습 시 `arguments.pkl`,
`weights/`, `log.txt`가 해당 폴더에 저장된다.

```bash
# CUDA: 코트 Hourglass
python -m hawk_eye.cli.main --mode train --task court --device cuda:0 \
  --data_path "${COURT_DATA}" --save_root ./model-store/court/my-run \
  --num_class 14 --epoch 100 --lr_milestone 90 --imsize 576 1024 --aug_policy 1

# CUDA: 공 Hourglass (data_train.pkl / data_val.pkl 필요)
python -m hawk_eye.cli.main --mode train --task ball --device cuda:0 \
  --data_path "${BALL_DATA}" --save_root ./model-store/ball/my-run \
  --num_class 1 --num_seq 1 --epoch 100 --lr_milestone 90 \
  --imsize 576 1024 --aug_policy 1

# CPU: CatBoost 바운스
python -m hawk_eye.cli.main --mode train --task bounce --device cpu \
  --data_path "${BALL_DATA}" --save_root ./model-store/bounce/my-run --num_seq 3
```

`--imsize`의 순서는 높이·너비다. 위 예시의 `576 1024`는
높이 576px, 너비 1024px를 뜻한다.
바운스 학습 결과는 `weights/ckpt.cbm`에 저장된다.

## 6. DL 평가와 이미지 데모

`--model_path`는 가중치 파일을 가리킨다.
모델 구성은 가중치 폴더의 상위 실험 폴더에 있는 `arguments.pkl`에서 복원하므로
가중치 파일과 이 파일을 함께 보관한다.

```bash
# 코트 DL val 평가
python -m hawk_eye.cli.main --mode val --device cuda:0 \
  --data_path "${COURT_DATA}" --model_path ./model-store/court/my-run/weights/ckpt.pth

# 이미지 데모
python -m hawk_eye.cli.main --mode demo --device cuda:0 \
  --data_path "${COURT_DATA}" --model_path ./model-store/court/my-run/weights/ckpt.pth \
  --image_path ./sample.png
```

`--data_path`는 이미지 데모에서도 필수 인자다.
공 모델도 해당 실험의 가중치와 데이터 경로로 바꿔 실행한다.
기본 출력은 실험 폴더의 `val/` 또는 `demo/`이며,
이미지 데모는 `demo.jpg`를 저장한다. `--save_root`로 출력 위치를 지정할 수 있다.

DL 영상 데모의 진입점은 다음과 같다.

```bash
python -m hawk_eye.cli.demo \
  --court_model_path ./model-store/court/my-run/weights/ckpt.pth \
  --ball_model_path ./model-store/ball/my-run/weights/ckpt.pth \
  --bounce_model_path ./model-store/bounce/my-run/weights/ckpt.cbm \
  --video_path ./sample.mp4
```

이 경로는 CUDA를 하드코딩하고 현재 작업 디렉터리의 `demo_result.mp4`로 저장한다.
좌표 스케일과 영상 루프 등 기존 동작의 검증이 남아 있는 실험 경로다.
이번 패키지 재편에서는 CUDA 학습·DL 실추론을 검증하지 않았다.

## 7. 출력과 평가 지표

| 실행 | 저장 항목 |
| --- | --- |
| classical 코트 평가 | `results.json`, `summary.csv`, `fail_triage.csv`, `metrics.txt`, 선택한 `vis/`, `manifest.json` |
| classical 공 평가 | `results.json`, `summary.csv`, `metrics.txt`, `manifest.json` |
| 공 추적 영상 | MP4, `manifest.json`; 일반 영상은 `.summary.json`, 코트 게이트 사용 시 `.court.json`도 저장 |
| DL 학습·평가 | 실험 폴더의 인자·가중치·로그 및 모드별 출력 |

영상의 자동 출력은 `data/outputs/tennis-analysis/<방법-구성해시>/<실행ID>/`다.
코트 게이트 사용 시 목표는 `pipeline`, 끄면 `ball_tracking`이다.
classical 실행의 명시 출력 폴더는 이미 존재하면 거부한다.
`manifest.json`은 실행 설정·코드 revision·명령·시각·완료 상태를 기록한다.
이 보호 규칙은 DL의 `--save_root`와 별개다.

GT는 정답 라벨, TP는 정답 검출, FN은 정답 누락, FP는 정답이 없는 곳의 검출을 뜻한다.
코트·공의 TP는 **score > 0.5, GT와 거리 < 7px**를 모두 만족해야 한다.
정확히 0.5 또는 7px인 경우는 TP가 아니다.
가시 GT가 있는 프레임에서 위치가 틀리면 FN으로 집계하며,
GT가 없을 때 검출하면 FP로 집계한다.
따라서 precision만으로 모든 위치 오검출을 설명할 수 없다.

호모그래피는 코트 평면의 좌표 변환이다.
공의 코트 좌표·속도 추정에는 **z=0인 바운스 지점에서만** 적용한다.
공중 공의 이미지 좌표를 그대로 지면 좌표로 변환해 속도를 계산하지 않는다.

## 8. 보조 명령과 확인

```bash
# 검토한 102개 val 라벨을 별도 데이터셋에 반영 (기존 목적지 거부)
python -m hawk_eye.cli.prepare_court_dataset \
  --destination ./data/TennisCourtDetector_v3_reviewed

# 결과 폴더 이관 계획만 확인 (실제 이관은 --apply)
python -m hawk_eye.cli.organize_outputs

# 옵션과 기본값 확인
python -m hawk_eye.cli.eval_court --help
python -m hawk_eye.cli.visualize_ball --help
python -m hawk_eye.cli.main --help

# 회귀 테스트
python -m unittest discover -s tests
```

라벨 보정 도구는 이 프로젝트에서 이미 검토한 v3 결과 파일을 입력으로 사용한다.
임의 데이터셋의 라벨을 자동으로 보정하는 범용 도구가 아니다.
검토 라벨과 비교한 점수는 독립 테스트 정확도와 구분해야 한다.

## 코드 구조

```text
hawk_eye/
├── cli/          # 인자 처리와 명령 실행
├── engine/       # 학습·DL 평가·이미지 데모
├── evaluation/   # classical 평가·판정·집계·영상 시각화
├── pipelines/    # 코트 게이트·구간 추적·DL 영상 데모
├── models/       # classical 검출기·Hourglass·CatBoost
├── datasets/     # 학습 데이터 로더·검토 데이터셋 생성
├── experiments/  # 실행 메타데이터·결과 폴더 관리
├── utils/        # I/O·히트맵·코트 기하
├── config.py
└── paths.py      # 저장소 루트 경로
```

내부 import는 `from hawk_eye.models.court_detector.classical import ClassicalCourtDetector`처럼 쓴다.
이전 루트 `main.py`, `models`, `datasets`, `utils` 경로의 호환 래퍼는 없다.
데이터·가중치·노트북은 기존 위치에 유지한다.


# Result

Local experiment records: [experiment index](./docs/experiments/README.md).
New runs share one [component-aware comparison table](./data/outputs/COMPARISON.md).
Historical results and their original catalog are preserved in the
[legacy archive](./data/output_backups/legacy-20261106-153552/outputs/README.md).
These docs and artifacts are local-only under the repository's current Git policy.

Recall and Precision (w/ score threshold: 0.5, distance threshold 7 pixels)

| Model | Evaluation split / labels | Recall | Precision | TP | FP | TN | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Court (DL Hourglass) | val 2,211 / original | 0.9620 | 0.9997 | 29662 | 8 | 111 | 1173 |
| Court (classical v3, no learning) | val 2,211 / original | 0.989298 | 0.999705 | 30505 | 9 | 110 | 330 |
| Court (classical v3, no learning) | train 6,630 / original | 0.988632 | 0.999891 | 91486 | 10 | 272 | 1052 |
| Court (classical v3, no learning) | train + val 8,841 / original | 0.988798 | 0.999844 | 121991 | 19 | 382 | 1382 |
| Court (classical v3, no learning) | val 2,211 / v3-reviewed | 1.000000 | 1.000000 | 30843 | 0 | 111 | 0 |
| Court (classical v3, no learning) | train + val 8,841 / v3-reviewed | 0.991474 | 0.999918 | 122329 | 10 | 383 | 1052 |
| Ball | original validation baseline | 0.9216 | 0.9984 | 4372 | 7 | 208 | 372 |
| Bounce | original validation baseline | 0.6794 | 0.7607 | 89 | 28 | 4484 | 42 |

The owner reviewed all 102 classical-v3 val failures and judged the original GT
incorrect. A separate dataset, `data/TennisCourtDetector_v3_reviewed`, replaces
those images' complete 14-point labels with the approved v3 projections; the
original dataset and all train labels remain unchanged. The reviewed-val result
measures agreement with these v3-derived labels, not independent accuracy.

The original train + val row combines saved train and original-val confusion
counts; both val runs produced identical detections. DL was evaluated only on the
original val labels, so compare it with the classical original-val row. Classical
v3 needs no training, but its parameters were developed using val; the expanded
evaluation is not an external test. The 295 train mismatches await manual review.
See the [court experiment record](./docs/experiments/court_detection.md#ct-004-결과)
and [saved evaluation](./data/output_backups/legacy-20261106-153552/outputs/court_detection/classical-v3/tenniscourt-all-v3-reviewed-labels/RUN.md).

Demo video

![demo](./assets/demo.gif)

# Todo
- [x] Court edge detection
- [x] Ball detection and bounce detection
- [ ] Player pose estimation
- [ ] Match summary (e.g., ball speed, ...)
- [ ] Improve the court edge detection algorithm
  - [ ] Utilize more recent keypoint detection models
    - [ ] _Deep High-Resolution Representation Learning for Human Pose Estimation_, 2019 CVPR
    - [ ] _Sapiens: Foundation for Human Vision Models_, 2024 ECCV
  - [ ] Enhance the post-processing algorithm
    - [ ] Improve an image processing-based edge detection algorithm
- [ ] Improve the ball detection algorithm
- [ ] Improve the bounce detection algorithm
- [ ] Develop a unified model for court, ball detection, and human pose estimation

# Reference
- TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports Applications [2019, arXiv](https://arxiv.org/pdf/1907.03698)
- https://github.com/yastrebksv/TennisProject
