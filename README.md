# team2-pacs-term-project

초급프로젝트 2조 · 교육용 흉부 X-ray 판독 연습 PACS

흉부 X-ray 케이스를 저장·검색·열람·처리·검토하는 교육용 웹 PACS 위에, 정답을 숨긴 채 판독하고 제출 즉시 판단과 위치를 자동 채점해 내 판독 · AI · 정답을 겹쳐 비교하는 판독 연습 기능을 제공한다.

> **공개 데이터를 기반으로 한 모의 사례·교육용이며, 실제 진단이 아님** (데이터: RSNA Pneumonia Detection)

## 팀원

| 이름 | GitHub | 담당 |
|---|---|---|
| 한지원 | https://github.com/jiwon051 | 저장소 기본 설정·JCloud 배포·로그인 화면·실습생 목록 화면·결과 표·시연 데이터·AI 추론·임계값 실험, Median |
| 강민아 | https://github.com/202311397 | Firebase 설정·DB 공통 모듈·권한·상태 전이·채점·판독 리포트·케이스 목록·배정, Otsu |
| 김려원 | https://github.com/ryeowon0724 | DICOM 검사·변환·파일 저장·케이스 등록·정답 입력·피드백 대기·피드백 코멘트·완료 업무, Canny |
| 김수아 | https://github.com/snsbsjs | 뷰어·영상처리·ROI·판독 화면·알고리즘 비교 실험, CLAHE |

협업 규칙(브랜치·커밋·PR·리뷰)은 [CONTRIBUTING.md](CONTRIBUTING.md)를 따른다.

## 기술 구성

| 구분 | 사용 기술 |
|---|---|
| 언어·화면 | Python 3.12, Streamlit (멀티페이지), Plotly (뷰어) |
| 로그인 | Firebase Authentication (이메일/비밀번호) |
| 데이터베이스 | Cloud Firestore |
| 영상 저장 | JCloud 서버 폴더 (`PACS_DATA_DIR`) |
| 영상 처리 | OpenCV (`opencv-python-headless`), pydicom, Pillow |
| AI | 폐렴 의심 음영 검출: YOLOv8s RSNA Pneumonia (Hugging Face `jayanthapoojary1989/rsna-pneumonia-yolov8s`, 파일 `pytorch_yolov8_model.pt`, 커밋 `caf04c9`) |
| 배포 | JCloud (student.medium 인스턴스: RAM 4GiB, vCPU 4, Ubuntu 24.04), systemd 서비스 |

## 목차

1. Requirements (설치할 도구와 버전)
2. 설치
3. 환경 변수 설정 (.env)
4. Firebase 설정
5. 로컬 실행
6. 테스트 실행
7. 시연 데이터 준비
8. JCloud 배포·재시작·복구
9. 데이터 출처와 이용 조건
10. 외부 자료 활용

## 1. Requirements

| 도구 | 버전 | 설치 확인 |
|---|---|---|
| Python | 3.12 (팀원 PC·JCloud 모두) | `python --version` |
| Git | — | `git --version` |

라이브러리 버전은 `requirements.txt` 에 고정한다.

## 2. 설치

Python 3.12로 가상환경을 만들어 그 안에서 설치·실행한다.

```bash
# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate

# macOS·Linux
python3.12 -m venv .venv
source .venv/bin/activate

python --version   # Python 3.12.x 인지 확인
```

- `py -3.12` 에서 3.12를 찾을 수 없다고 나오면 python.org에서 Python 3.12를 설치한 뒤 다시 만든다.

1. 라이브러리를 설치한다. `requirements.txt` 가 CPU 전용 torch 저장소를 함께 쓴다.
   ```bash
   pip install -r requirements.txt
   ```
2. ultralytics가 함께 설치하는 화면용 OpenCV를 headless로 바꾼다.
   ```bash
   pip uninstall -y opencv-python
   pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95
   ```
3. `.env` 를 만든다 (3장).

## 3. 환경 변수 설정 (.env)

`.env.example`을 복사해 `.env`를 만들고 값을 채운다. `.env`는 저장소에 올리지 않는다.

| 변수 | 내용 | 예 |
|---|---|---|
| `PACS_DATA_DIR` | 영상 데이터 폴더 (저장소 밖). 아래에 `originals/`·`views/`·`results/`·`models/` 가 생긴다 | `C:\pacs_data`, 서버 `/home/ubuntu/pacs_data` |
| `FIREBASE_CREDENTIALS` | Firebase 서비스 계정 키 파일 경로 (저장소 밖, 4장 5번) | `C:\pacs_secret\키파일.json` |
| `FIREBASE_WEB_API_KEY` | Firebase 웹 API 키. 로그인 요청에 쓴다 (4장 6번) | — |
| `TEST_PASSWORD` | 테스트 계정(지도자 1 · 실습생 3) 공통 비밀번호. 시드 스크립트가 계정을 만들 때 쓴다. 값은 LMS 제출란에만 적는다 | — |

## 4. Firebase 설정

1. [Firebase 콘솔](https://console.firebase.google.com)에서 프로젝트를 만든다.
2. **Authentication** → 로그인 방법에서 **이메일/비밀번호**를 사용 설정한다.
3. **Firestore Database**를 만든다.
4. Firestore의 **규칙** 탭에 저장소의 `firestore.rules` 내용을 붙여넣고 게시한다. 브라우저에서의 직접 접근을 모두 거절하는 규칙이며, 앱은 서버(firebase-admin)를 통해서만 Firestore에 접근한다.
5. 프로젝트 설정 → **서비스 계정**에서 새 비공개 키(JSON)를 내려받아 **저장소 밖**에 두고, 그 경로를 `.env` 의 `FIREBASE_CREDENTIALS` 에 적는다.
6. 프로젝트 설정 → **일반**의 웹 API 키를 `.env` 의 `FIREBASE_WEB_API_KEY` 에 적는다.

키 파일과 키 값은 저장소·Issue·PR에 절대 올리지 않는다.

## 5. 로컬 실행

```bash
streamlit run app.py
```

- 처음 실행할 때 AI 모델 파일을 Hugging Face에서 고정 커밋(`caf04c982fb24a988122f444c46a2960934b65b7`)으로 내려받아 `PACS_DATA_DIR/models/` 에 저장하고, 다음 실행부터는 저장된 파일을 쓴다. 모델 파일은 저장소에 넣지 않는다.
- 모델 파일의 SHA-256이 `a514f8e1706dcb640198e84813372cd122c57d3fa47b993a9a7900d247dbae43` 과 다르면 모델을 불러오지 않고, 케이스 등록 화면에 AI 실패 이유가 표시된다. 이때 `PACS_DATA_DIR/models/` 의 파일을 지우고 다시 실행한다.
- 사이드바 맨 아래에 지금 실행 중인 코드의 커밋 7자리가 표시된다.

## 6. 테스트 실행

```bash
pytest
```

실험 스크립트 (시연 데이터 준비 후 실행)

| 실험 | 명령 | 결과 |
|---|---|---|
| 영상처리 알고리즘 비교 | `python experiments/run_all.py` | `experiments/results/` 에 알고리즘별 CSV·비교 그리드 PNG |
| AI 임계값 비교 | `python scripts/threshold_experiment.py /home/ubuntu/pacs_demo` | 임계값 0.1~0.5별 민감도·특이도·구역 적중률 표 |

## 7. 시연 데이터 준비

1. Kaggle에 로그인하고 RSNA Pneumonia Detection Challenge 대회 규칙에 동의한 뒤 데이터를 내려받는다.
2. 시연용 30케이스(폐렴 의심 15 · 정상 15)는 정답이 공개된 `stage_2_train_images` 에서만 고른다.
3. 원본 영상은 GitHub에 올리지 않는다.
4. 테스트 계정은 지도자 1 · 실습생 3이며, 비밀번호는 LMS 제출란에만 적는다.

시드 스크립트가 만드는 시연 데이터

| 구분 | 내용 |
|---|---|
| 접수 케이스 26 | 정답(RSNA 라벨)까지 등록 |
| 정답 대기 케이스 2 | 등록만 함. 시연에서 AI 초안 → 정답 확정을 보여 줌 |
| 시연 중 업로드 2 | 시드로 등록하지 않음. 시연에서 케이스 등록 화면으로 직접 올림 |
| 실습생별 배정 | 모의 판독 리포트 20 (피드백 완료 10 · 채점 완료 10) + 배정 3 + 판독 중 1, 배정하지 않은 케이스 2 |

시연용 파일 공유

| 파일 | 위치 | 받는 곳 |
|---|---|---|
| 원본 30케이스 (`cases30.csv` + `.dcm` 30개) | 팀 비공개 드라이브 `team2-pacs-data` | 각자 `C:\pacs_demo\` (서버는 `/home/ubuntu/pacs_demo`) |
| 시드 뒤 영상 폴더 (`originals/`, `views/` zip) | 같은 드라이브 | 각자 `.env` 의 `PACS_DATA_DIR` 에 푼다 |

시드 실행 (JCloud 서버에서만, 저장소 폴더에서 가상환경을 켜고 `.env` 를 채운 뒤)

0. 원본 30케이스를 서버로 복사한다 (PC에서 실행).
   ```bash
   scp -P 10206 -r C:\pacs_demo ubuntu@s.jedutools.io:/home/ubuntu/
   ```
   서버에서 `source .venv/bin/activate` 로 가상환경을 켠다.
1. 다시 시드할 때는 먼저 초기화한다: Firestore에서 `users` 를 뺀 모든 컬렉션과 서버 `PACS_DATA_DIR` 의 `originals/`·`views/`·`results/` 를 비운다. 초기화하지 않고 실행하면 "이미 시드한 데이터가 있습니다. 02 11장대로 초기화한 뒤 다시 실행하세요." 를 출력하고 멈춘다 (02 11장 = 이 1번).
   - Firestore: Firebase 콘솔 → Firestore Database → 데이터에서 `users` 를 뺀 컬렉션(`cases`, `answer_keys`, `ai_results`, `assignments`, `attempts`, `feedback`, `processing_logs`, `status_history`, `meta`)마다 컬렉션 삭제
   - 서버 폴더:
     ```bash
     rm -rf /home/ubuntu/pacs_data/originals/* /home/ubuntu/pacs_data/views/* /home/ubuntu/pacs_data/results/*
     ```
2. 시드를 실행한다. 계정은 같은 이메일이 있으면 새로 만들지 않는다.
   ```bash
   python scripts/seed_demo.py /home/ubuntu/pacs_demo
   ```
3. AI 결과를 정한 임계값(0.2)으로 다시 계산한다.
   ```bash
   python scripts/threshold_experiment.py /home/ubuntu/pacs_demo --apply 0.2
   ```
4. 서버의 `originals/`·`views/` 를 zip으로 묶어 드라이브에 올리고, 팀원은 받아서 자기 `PACS_DATA_DIR` 에 푼다.

## 8. JCloud 배포·재시작·복구

### 처음 설치

1. JCloud 콘솔의 인스턴스 세부 정보 → 접속 주소에서 내부 포트 8080 의 공인 포트를 확인한다 (이 인스턴스: `s.jedutools.io:50206`). 서비스는 8080 으로 실행된다.
2. 인스턴스에 접속해 저장소를 내려받고 2장 순서대로 가상환경과 라이브러리를 설치한다.
   ```bash
   ssh -p 10206 ubuntu@s.jedutools.io
   git clone https://github.com/jiwon051/team2-pacs-term-project.git
   cd team2-pacs-term-project
   ```
3. `.env` 를 만든다 (3장). `PACS_DATA_DIR=/home/ubuntu/pacs_data` 로 두고, Firebase 키 파일은 `scp` 로 저장소 밖(예: `/home/ubuntu/`)에 올려 그 경로를 `FIREBASE_CREDENTIALS` 에 적는다.
4. 스왑(4GiB)과 서비스를 등록한다.
   ```bash
   bash scripts/deploy/install_service.sh
   ```
5. 브라우저에서 `http://s.jedutools.io:50206` (내부 포트 8080 의 공인 주소)로 접속해 로그인한다. 사이드바의 커밋 7자리가 제출 기준 커밋과 같은지 확인한다.

### 코드 갱신

```bash
bash scripts/deploy/update.sh
```

### 상태 확인·재시작·로그

| 작업 | 명령 |
|---|---|
| 상태 확인 | `systemctl status pacs` |
| 재시작 | `sudo systemctl restart pacs` |
| 로그 보기 | `journalctl -u pacs -n 100` |
| 메모리 확인 | `free -h` |

- 서비스는 `Restart=always` 이고 부팅할 때 자동으로 켜진다. 인스턴스를 재부팅해도 앱이 다시 실행된다.

### 복구

1. 접속이 안 되면 `systemctl status pacs` 로 상태를 보고 `sudo systemctl restart pacs` 로 재시작한다.
2. 계속 실패하면 `journalctl -u pacs -n 100` 로 오류를 확인한다.
3. 인스턴스를 새로 만들어야 하면 "처음 설치"를 다시 하고, `PACS_DATA_DIR` 의 데이터를 옮기거나 7장 시연 데이터 준비를 다시 한다.

## 9. 데이터 출처와 이용 조건

- 데이터: RSNA Pneumonia Detection Challenge (Kaggle). 원본 영상은 NIH Chest X-ray Dataset에서 왔다.
- 이용 조건 (RSNA "Pneumonia Detection Challenge Terms of Use and Attribution"): 학술 연구·교육 등의 목적으로 이용할 수 있으며, 영상 속 개인을 식별하거나 연락하려 해서는 안 되고, 데이터를 공유·재배포할 때는 아래 출처를 표기해야 한다.
- 이 프로젝트: 수업용 · 비상업 · 교육 목적으로 사용한다. 영상은 로그인한 사용자에게만 보이며, 영상·라벨 데이터는 저장소에 포함하지 않는다.

출처 표기

- NIH Chest X-ray Dataset (데이터 제공: NIH Clinical Center)
  - https://nihcc.app.box.com/v/ChestXray-NIHCC
  - Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri, Ronald Summers, ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases, IEEE CVPR, pp. 3462-3471, 2017
- RSNA-STR Pneumonia Detection Challenge (영상 데이터·라벨)
  - https://www.rsna.org/education/ai-resources-and-training/ai-image-challenge/RSNA-Pneumonia-Detection-Challenge-2018
  - George Shih, Carol C. Wu, Safwan S. Halabi, Marc D. Kohli, Luciano M. Prevedello, Tessa S. Cook, Arjun Sharma, Judith K. Amorosa, Veronica Arteaga, Maya Galperin-Aizenberg, Ritu R. Gill, Myrna C.B. Godoy, Stephen Hobbs, Jean Jeudy, Archana Laroia, Palmi N. Shah, Dharshan Vummidi, Kavitha Yaddanapudi, Anouk Stein, Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia, Radiology: AI, January 30, 2019, https://doi.org/10.1148/ryai.2019180041

## 10. 외부 자료 활용

| 자료 | 출처 | 비고 |
|---|---|---|
| AI 검출 모델 | Hugging Face `jayanthapoojary1989/rsna-pneumonia-yolov8s` (`pytorch_yolov8_model.pt`, 커밋 `caf04c982fb24a988122f444c46a2960934b65b7`) | 공개 사전학습 모델을 그대로 사용. 라이선스 미표시, 교육용으로만 사용 |
| AI 코딩 도구 | Claude Code (Anthropic) | 코드·문서 작성 보조. 결과는 팀원이 검토·수정하고 pytest·화면으로 확인 |

(그 밖의 외부 자료는 사용할 때 이 표에 추가)
