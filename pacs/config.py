"""환경 변수와 코드 값 상수를 한 곳에 모은다.

필드 이름·코드 값은 데이터 명세서, 계산 상수는 계산·처리 규칙을 따른다.
화면·계산 코드에는 숫자나 코드 문자열을 직접 쓰지 말고 여기 상수를 가져다 쓴다.
"""

import os
from datetime import timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# 환경 변수 (.env)
# ---------------------------------------------------------------------------
PACS_DATA_DIR = Path(os.getenv("PACS_DATA_DIR", ""))
FIREBASE_CREDENTIALS = os.getenv("FIREBASE_CREDENTIALS", "")
FIREBASE_WEB_API_KEY = os.getenv("FIREBASE_WEB_API_KEY", "")
TEST_PASSWORD = os.getenv("TEST_PASSWORD", "")  # 테스트 계정 공통 비밀번호. 시드가 계정을 만들 때 쓴다 (프로젝트 규칙서 6장)

# 로그인 (Firebase Auth REST API)
FIREBASE_SIGN_IN_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
AUTH_TIMEOUT_SEC = 10  # 로그인 요청 대기 시간(초)
AUTH_CLOCK_SKEW_SEC = 10  # 토큰 검증 때 허용하는 PC·서버 시계 차이(초). firebase-admin 허용 범위 0~60

# 영상 폴더 (PACS_DATA_DIR 기준 상대 경로)
ORIGINALS_DIR = "originals"
VIEWS_DIR = "views"
RESULTS_DIR = "results"
MODELS_DIR = "models"

# ---------------------------------------------------------------------------
# 역할
# ---------------------------------------------------------------------------
ROLE_STUDENT = "student"
ROLE_INSTRUCTOR = "instructor"
ROLES = (ROLE_STUDENT, ROLE_INSTRUCTOR)
ROLE_NAMES = {ROLE_STUDENT: "실습생", ROLE_INSTRUCTOR: "지도자"}

# ---------------------------------------------------------------------------
# 상태
# ---------------------------------------------------------------------------
# 케이스 단위 (cases.status)
CASE_PENDING_ANSWER = "pending_answer"
CASE_READY = "ready"

# 배정 단위 (assignments.status)
ASSIGNED = "assigned"
IN_REVIEW = "in_review"
GRADED = "graded"
FEEDBACK_DONE = "feedback_done"
CANCELLED = "cancelled"

# 화면에 보이는 이름과 배지 색 (화면 명세서 4.3)
STATUS_NAMES = {
    CASE_PENDING_ANSWER: "정답 대기",
    CASE_READY: "접수",
    ASSIGNED: "배정",
    IN_REVIEW: "판독 중",
    GRADED: "채점 완료",
    FEEDBACK_DONE: "피드백 완료",
    CANCELLED: "취소됨",
}
STATUS_COLORS = {
    CASE_PENDING_ANSWER: "yellow",
    CASE_READY: "gray",
    ASSIGNED: "gray",
    IN_REVIEW: "blue",
    GRADED: "green",
    FEEDBACK_DONE: "violet",
    CANCELLED: "red",
}
# 표의 상태 칸 글자 색 (CSS). 배지용 색 이름(STATUS_COLORS)은 CSS에서 짙게 나와 어두운 테마에서 안 보여 밝은 색을 따로 둔다
STATUS_TEXT_COLORS = {
    CASE_PENDING_ANSWER: "#FACC15",
    CASE_READY: "#9CA3AF",
    ASSIGNED: "#9CA3AF",
    IN_REVIEW: "#60A5FA",
    GRADED: "#4ADE80",
    FEEDBACK_DONE: "#C084FC",
    CANCELLED: "#F87171",
}

# 실습생 내 과제(S-02) 탭 이름 (화면 명세서 4.3)
TAB_UNREAD = "미판독"
TAB_GRADED = "판독 완료"
TAB_FEEDBACK = "피드백 완료"

# 실습생 내 과제(S-02) 탭과 그 탭에 들어가는 배정 상태 (화면 명세서 4.3). 취소됨은 어느 탭에도 없다.
STUDENT_TABS = {
    TAB_UNREAD: (ASSIGNED, IN_REVIEW),
    TAB_GRADED: (GRADED,),
    TAB_FEEDBACK: (FEEDBACK_DONE,),
}

# 내 과제(S-02)에서 줄을 고르면 여는 화면 파일 (화면 명세서 7.2)
REVIEW_PAGE = "pages/student_review.py"  # S-03 판독
REPORT_PAGE = "pages/report.py"  # S-04 판독 리포트
# 케이스 목록(S-06)의 [정답 입력]·[정답 보기·수정]이 여는 화면 파일 (화면 명세서 7.6)
ANSWER_PAGE = "pages/instructor_answer.py"  # S-08 정답 입력
# 로그인 뒤 첫 화면이자 판독 리포트(S-04)의 [목록으로]가 여는 화면 파일 (화면 명세서 2장, 4.7)
HOME_PAGES = {
    ROLE_STUDENT: "pages/student_worklist.py",  # S-02 내 과제
    ROLE_INSTRUCTOR: "pages/instructor_cases.py",  # S-06 케이스 목록
}

# ---------------------------------------------------------------------------
# 판단
# ---------------------------------------------------------------------------
LABEL_NORMAL = "normal"
LABEL_PNEUMONIA = "pneumonia"
LABELS = (LABEL_NORMAL, LABEL_PNEUMONIA)
LABEL_NAMES = {LABEL_NORMAL: "정상", LABEL_PNEUMONIA: "폐렴 의심"}
ANSWER_FILTER_NONE = "none"  # 케이스 목록 정답 판단 검색의 "정답 없음" (화면 명세서 7.6)

# ---------------------------------------------------------------------------
# 구역 (환자 기준 우·좌 × 상·중·하). 저장할 때 늘 이 순서로 정렬한다.
# ---------------------------------------------------------------------------
ZONES = ("RU", "RM", "RL", "LU", "LM", "LL")
ZONE_NAMES = {
    "RU": "우상",
    "RM": "우중",
    "RL": "우하",
    "LU": "좌상",
    "LM": "좌중",
    "LL": "좌하",
}
# 박스 넓이 중 이 비율 이상이 들어간 칸을 구역으로 인정한다 (계산·처리 규칙 4장)
ZONE_MIN_RATIO = 0.25

# ---------------------------------------------------------------------------
# 영상처리 (계산·처리 규칙 7.2)
# ---------------------------------------------------------------------------
ALGO_CLAHE = "clahe"
ALGO_MEDIAN = "median"
ALGO_OTSU = "otsu"
ALGO_CANNY = "canny"
ALGORITHMS = (ALGO_CLAHE, ALGO_MEDIAN, ALGO_OTSU, ALGO_CANNY)
ALGORITHM_NAMES = {
    ALGO_CLAHE: "CLAHE",
    ALGO_MEDIAN: "Median",
    ALGO_OTSU: "Otsu",
    ALGO_CANNY: "Canny",
}

# 파라미터별 허용 값과 기본값
PROCESSING_PARAMS = {
    ALGO_CLAHE: {
        "clip_limit": {"values": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], "default": 2.0},
        "tile": {"values": [4, 8, 16], "default": 8},
    },
    ALGO_MEDIAN: {
        "kernel": {"values": [3, 5, 7], "default": 3},
    },
    ALGO_OTSU: {
        "blur": {"values": [0, 3, 5, 7], "default": 0},
    },
    ALGO_CANNY: {
        "low": {"min": 0, "max": 255, "default": 50},
        "high": {"min": 0, "max": 255, "default": 150},
        "sigma": {"values": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "default": 1.0},
    },
}

# 처리 함수 버전 (processing_logs.version). 함수 동작을 고치면 올린다.
PROCESSING_VERSION = "1.0"

# 알고리즘 비교 실험 (계산·처리 규칙 7.3). 저장소 맨 위 기준 경로
EXPERIMENT_CASES_FILE = "experiments/cases.txt"  # 비교 대상 영상 6장과 정상 사진 고정 ROI
EXPERIMENT_RESULTS_DIR = "experiments/results"   # 결과 CSV·비교 그리드 PNG
# Canny 실험 조합: (low, high) × sigma. CLAHE·Median·Otsu 는 PROCESSING_PARAMS 허용 값을 그대로 쓴다
EXPERIMENT_CANNY_PARAMS = {
    "thresholds": ((25, 75), (50, 150), (100, 200)),
    "sigmas": (0.0, 1.0, 2.0),
}
EXPERIMENT_SOBEL_KSIZE = 3  # Median 보조 지표: 음영 ROI 테두리 Sobel 기울기 커널 크기

# ---------------------------------------------------------------------------
# 업로드 (계산·처리 규칙 2장)
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = 20

# ---------------------------------------------------------------------------
# AI (계산·처리 규칙 11~14장)
# ---------------------------------------------------------------------------
MODEL_NAME = "YOLOv8s RSNA Pneumonia"
MODEL_REPO = "jayanthapoojary1989/rsna-pneumonia-yolov8s"
MODEL_FILE = "pytorch_yolov8_model.pt"
MODEL_REVISION = "caf04c982fb24a988122f444c46a2960934b65b7"
MODEL_SHA256 = "a514f8e1706dcb640198e84813372cd122c57d3fa47b993a9a7900d247dbae43"
AI_INPUT_SIZE = 640
AI_MIN_CONF = 0.1  # 추론할 때 받는 확신도 하한
AI_THRESHOLD = 0.2  # 임계값 실험(계산·처리 규칙 12.1) 결과. 바꾸면 threshold_experiment.py --apply 로 저장된 결과를 다시 계산한다
AI_DONE = "done"
AI_FAILED = "failed"
TORCH_THREADS = 2
THRESHOLD_CANDIDATES = (0.1, 0.2, 0.3, 0.4, 0.5)  # 임계값 실험에서 비교할 값 (계산·처리 규칙 12.1)

# 시연 케이스 목록 파일 (데이터 명세서 11장). 원본 폴더 안에 있고, 박스 1개당 한 줄 (정상은 박스 칸이 빈 줄)
DEMO_CSV = "cases30.csv"
CSV_PATIENT_ID = "patientId"
CSV_X = "x"
CSV_Y = "y"
CSV_W = "width"
CSV_H = "height"

# 시연 데이터 구성 (데이터 명세서 11장)
SEED_PENDING_PER_LABEL = 1  # 정답 대기: 폐렴 의심 1 · 정상 1 (등록만 하고 정답은 비워 둔다)
SEED_UPLOAD_PER_LABEL = 1   # 시연 중 업로드: 폐렴 의심 1 · 정상 1 (시드로 등록하지 않는다)
SEED_READY_COUNT = 26       # 접수: 시드가 RSNA 라벨로 정답을 넣는다
SEED_FEEDBACK_PER_STUDENT = 10  # 실습생마다 모의 판독 리포트 중 피드백 완료
SEED_GRADED_PER_STUDENT = 10    # 실습생마다 모의 판독 리포트 중 채점 완료
SEED_ASSIGNED_PER_STUDENT = 3   # 실습생마다 배정만 한 케이스
SEED_IN_REVIEW_PER_STUDENT = 1  # 실습생마다 판독 중(임시 저장 있음) 케이스. 남은 케이스는 배정하지 않는다
# 테스트 계정 (지도자 1, 실습생 3). 비밀번호는 TEST_PASSWORD
SEED_INSTRUCTOR = {"email": "instructor1@team2pacs.test", "name": "지도자1"}
SEED_STUDENTS = (
    {"email": "student-a@team2pacs.test", "name": "실습생A"},
    {"email": "student-b@team2pacs.test", "name": "실습생B"},
    {"email": "student-c@team2pacs.test", "name": "실습생C"},
)
SEED_MOCK_ACCURACY = (0.85, 0.70, 0.55)  # 실습생 순서대로 모의 답안이 판단·구역 모두 맞을 확률
SEED_RANDOM_SEED = 2026  # 모의 답안 난수 시작값. 다시 돌려도 같은 답안이 나오게 고정

# ---------------------------------------------------------------------------
# 시간 (화면 표시는 한국 시간)
# ---------------------------------------------------------------------------
KST = timezone(timedelta(hours=9))
TIME_FORMAT = "%Y-%m-%d %H:%M"

# ---------------------------------------------------------------------------
# 결과 표 (S-11)
# ---------------------------------------------------------------------------
RESULTS_CACHE_TTL = 60  # 결과 표를 다시 읽기 전까지 캐시해 두는 시간(초). 많이 읽는 화면이라 짧게 캐시 (N-08)

# ---------------------------------------------------------------------------
# 뷰어 (화면 명세서 5.2·5.4·5.5)
# ---------------------------------------------------------------------------
OVERLAY_ANSWER = {"color": "#22C55E", "width": 3, "dash": "solid"}  # 정답 박스: 초록 실선
OVERLAY_AI = {"color": "#F97316", "width": 2, "dash": "dash"}       # AI 박스: 주황 긴 점선 (dash)
OVERLAY_ROI = {"color": "#FACC15", "width": 2, "dash": "solid"}     # ROI: 노랑 실선
OVERLAY_CHECKED_ZONE = {"color": "#3B82F6", "opacity": 0.35}        # 내가 체크한 구역: 파랑 반투명
OVERLAY_ZONE_GRID = {"color": "#9CA3AF", "width": 1, "dash": "dot"} # 구역 경계선: 회색 짧고 가는 점선 (dot)

VIEWER_ZOOM_OUT = 2               # [축소] 한 번에 넓히는 배율
VIEWER_CORNER_COLOR = "#D1D5DB"   # 영상 귀퉁이 정보 글자색 (밝은 회색)
VIEWER_CORNER_FONT_SIZE = 12      # 영상 귀퉁이 정보 글자 크기 (작은 글씨)
VIEWER_HEIGHT = 700               # 뷰어 영상 칸 높이(px)
