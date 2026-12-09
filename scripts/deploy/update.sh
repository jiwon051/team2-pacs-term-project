#!/usr/bin/env bash
# JCloud 코드 갱신·재시작 (프로젝트 규칙서 6.2·6.4, README 8장).
# 실행: bash scripts/deploy/update.sh   (sudo 없이)
set -euo pipefail

SERVICE_NAME=pacs
OPENCV_HEADLESS="opencv-python-headless==5.1.0.95"

if [ "$(id -u)" -eq 0 ]; then
    echo "sudo 없이 실행하세요: bash scripts/deploy/update.sh"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PIP="${REPO_DIR}/.venv/bin/pip"
cd "${REPO_DIR}"

# 1. 코드 갱신
git pull --ff-only

# 2. 라이브러리 (README 2장)
"${PIP}" install -r requirements.txt
if "${PIP}" show opencv-python > /dev/null 2>&1; then
    "${PIP}" uninstall -y opencv-python
    "${PIP}" install --force-reinstall --no-deps "${OPENCV_HEADLESS}"
fi

# 3. 재시작 (사이드바 버전은 앱이 켜질 때 새로 읽는다)
sudo systemctl restart "${SERVICE_NAME}"

systemctl status "${SERVICE_NAME}" --no-pager || true
echo
echo "배포 커밋: $(git rev-parse --short=7 HEAD)  (사이드바 맨 아래 버전과 같은지 확인)"
