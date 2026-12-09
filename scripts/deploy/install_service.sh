#!/usr/bin/env bash
# JCloud 처음 설치: 스왑 4GiB와 systemd 서비스 pacs 를 등록한다 (프로젝트 규칙서 6.4, README 8장).
# 실행: bash scripts/deploy/install_service.sh   (sudo 없이, 앱을 실행할 일반 사용자로)
set -euo pipefail

SWAP_FILE=/swapfile
SWAP_SIZE=4G
SWAP_BYTES=$((4 * 1024 * 1024 * 1024))
SERVICE_NAME=pacs
SERVICE_DST=/etc/systemd/system/${SERVICE_NAME}.service

# 1. 실행 사용자 확인: 앱은 일반 사용자로 실행한다
if [ "$(id -u)" -eq 0 ]; then
    echo "sudo 없이 실행하세요: bash scripts/deploy/install_service.sh"
    exit 1
fi
APP_USER="$(id -un)"

# 2. 저장소 위치: 이 스크립트 파일 위치(scripts/deploy/) 기준으로 두 단계 위
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SERVICE_SRC="${SCRIPT_DIR}/${SERVICE_NAME}.service"

# 3. 설치 전 준비 확인 (README 2·3장)
if [ ! -x "${REPO_DIR}/.venv/bin/streamlit" ]; then
    echo "가상환경(.venv)이나 streamlit 이 없습니다. README 2장 순서대로 먼저 설치하세요."
    exit 1
fi
if [ ! -f "${REPO_DIR}/.env" ]; then
    echo ".env 가 없습니다. README 3장·8장대로 먼저 만드세요 (PACS_DATA_DIR=/home/ubuntu/pacs_data)."
    exit 1
fi

echo "사용자: ${APP_USER}"
echo "저장소: ${REPO_DIR}"

# 4. 스왑 4GiB: 없거나 크기가 4GiB가 아니면 새로 만들고, 부팅 시 켜지게 /etc/fstab 에 한 번만 등록
#    (JCloud 이미지에는 1GiB /swapfile 이 미리 있을 수 있다)
if [ -f "${SWAP_FILE}" ] && [ "$(stat -c %s "${SWAP_FILE}")" -eq "${SWAP_BYTES}" ]; then
    echo "스왑 파일이 이미 ${SWAP_SIZE} 입니다: ${SWAP_FILE}"
else
    if swapon --show=NAME --noheadings | grep -qx "${SWAP_FILE}"; then
        sudo swapoff "${SWAP_FILE}"
    fi
    echo "스왑 파일 ${SWAP_SIZE} 를 만듭니다."
    sudo rm -f "${SWAP_FILE}"
    sudo fallocate -l "${SWAP_SIZE}" "${SWAP_FILE}"
    sudo chmod 600 "${SWAP_FILE}"
    sudo mkswap "${SWAP_FILE}"
fi
if ! swapon --show=NAME --noheadings | grep -qx "${SWAP_FILE}"; then
    sudo swapon "${SWAP_FILE}"
fi
if ! grep -qE "^${SWAP_FILE}[[:space:]]" /etc/fstab; then
    echo "${SWAP_FILE} none swap sw 0 0" | sudo tee -a /etc/fstab > /dev/null
fi

# 5. 서비스 등록: 사용자·저장소 위치를 채워 설치하고, 부팅 시 자동 시작 + 지금 시작
sed -e "s|{{USER}}|${APP_USER}|g" -e "s|{{REPO_DIR}}|${REPO_DIR}|g" "${SERVICE_SRC}" \
    | sudo tee "${SERVICE_DST}" > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
sudo systemctl restart "${SERVICE_NAME}"

# 6. 결과 확인
echo
systemctl status "${SERVICE_NAME}" --no-pager || true
echo
free -h
echo
echo "배포 커밋: $(git -C "${REPO_DIR}" rev-parse --short=7 HEAD)  (사이드바 맨 아래 버전과 같은지 확인)"
