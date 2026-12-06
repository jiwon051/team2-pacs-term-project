# 협업 규칙

모든 작업은 **Issue → 브랜치 → 커밋 → Pull Request → 리뷰 → 병합** 순서로 한다. main 브랜치에 직접 커밋하지 않는다.

## 1. 처음 한 번

```bash
# 본인 이름과 GitHub 이메일로 설정 (커밋 작성자로 기록된다)
git config --global user.name "본인 이름"
git config --global user.email "GitHub에 등록한 이메일"

# 저장소 내려받기
git clone https://github.com/jiwon051/team2-pacs-term-project.git
cd team2-pacs-term-project
```

그다음 README 2~5장대로 가상환경·라이브러리·`.env` 를 준비하고 `streamlit run app.py`, `pytest` 가 되는지 확인한다.

## 2. 작업 하나를 하는 순서

| 순서 | 할 일 | 명령 / 위치 |
|---|---|---|
| 1 | Issue 만들기 (양식: 기능 또는 오류). 제목에 요구사항 번호 | GitHub → Issues → New issue. 예: `[R-07] 뷰어 확대·이동` |
| 2 | main을 최신으로 | `git switch main` → `git pull` |
| 3 | 브랜치 만들기 | `git switch -c feat/12-viewer` |
| 4 | 코드 작성 + 테스트 작성 | `pytest` 로 확인 |
| 5 | 커밋 (의미 있는 단위로 자주) | `git add 파일이름` → `git commit -m "feat: 뷰어 확대 모드 추가 (작은 음영 확인용)"` |
| 6 | 올리기 | `git push -u origin feat/12-viewer` (두 번째부터는 `git push`) |
| 7 | Pull Request 만들기 | GitHub에 뜨는 "Compare & pull request" → 양식 채우기 → 리뷰어 지정 |
| 8 | 리뷰 반영 | 같은 브랜치에서 고치고 커밋·push 하면 PR에 자동으로 붙는다. 반영한 내용은 리뷰 댓글에 답글로 남긴다 |
| 9 | 병합 | 리뷰어 1명이 승인하면 **작성자**가 "Create a merge commit"으로 병합한다 |
| 10 | 정리 | `git switch main` → `git pull` → 다음 작업은 다시 2번부터 |

## 3. 이름 규칙

### 브랜치

`종류/이슈번호-기능` · 예: `feat/12-viewer`, `fix/31-roi-range`

### 커밋 메시지

`접두사: 무엇을 왜` · 예: `feat: ROI 히스토그램 추가 (영역 밝기 분포 확인용)`

| 접두사 | 쓰는 경우 |
|---|---|
| `feat` | 새 기능·화면 (기능과 함께 쓴 테스트 포함) |
| `fix` | 오류 수정 |
| `docs` | README 등 설명 문서 |
| `test` | 테스트만 추가·수정 |
| `refactor` | 동작은 같고 구조만 정리 |
| `chore` | 설정·라이브러리·배포 (`requirements.txt`, `.env.example`, `firestore.rules`, `config.toml` 등) |

## 4. Pull Request

- 본문 양식(목적 · 변경 내용 · 테스트 결과 · `closes #번호`)을 모두 채운다. `closes #12` 를 적으면 병합할 때 Issue가 자동으로 닫힌다.
- PR 하나에는 Issue 하나의 작업만 담는다. 작게, 자주 올린다.
- 함께 작업했으면 참여자와 각자 한 일을 "변경 내용"에 구체적으로 적는다.

### 리뷰 순서

| PR 작성자 | 리뷰어 |
|---|---|
| A | B |
| B | C |
| C | D |
| D | A |

리뷰어는 코드를 실제로 내려받아 실행해 보고, 확인한 내용과 고칠 점을 댓글로 남긴다.

```bash
git fetch
git switch feat/12-viewer   # 리뷰할 브랜치
pytest
```

## 5. 지켜야 할 것

- `.env`, Firebase 서비스 계정 키(.json), JCloud 접속 키(.pem), 영상 데이터(.dcm)는 절대 올리지 않는다. `git add .` 대신 파일 이름을 지정해 추가하고, 커밋 전에 `git status` 로 확인한다.
- 다른 사람이 담당하는 파일을 고쳐야 하면 먼저 그 사람에게 알린다.
- 상수(코드 값, 범위, 경로)는 `pacs/config.py` 에서 가져다 쓴다. 화면·계산 코드에 숫자나 코드 문자열을 직접 쓰지 않는다.
- 화면 코드(`app.py`, `pages/`, `ui/`)는 Firestore와 파일을 직접 다루지 않고 `pacs/` 의 함수만 호출한다.

## 6. 자주 생기는 문제

| 상황 | 해결 |
|---|---|
| `git push` 가 거절됨 (main) | main에는 직접 올릴 수 없다. 브랜치를 만들어 PR로 올린다 |
| PR에 "This branch has conflicts" | `git switch 내브랜치` → `git pull origin main` → 충돌 난 파일에서 `<<<<<<<` ~ `>>>>>>>` 부분을 정리 → `git add 파일` → `git commit` → `git push` |
| 실수로 main에서 작업함 (아직 커밋 안 함) | `git switch -c feat/번호-기능` 으로 브랜치를 만들면 고친 내용이 그대로 따라온다 |
| 커밋 메시지를 잘못 씀 (아직 push 안 함) | `git commit --amend -m "새 메시지"` |
| `.env` 를 커밋해 버림 | push 하지 말고 팀에 바로 알린다. 이미 push 했다면 키를 새로 발급받아야 한다 |
