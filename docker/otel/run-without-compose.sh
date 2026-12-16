#!/bin/bash
#----------------------------------------------------------------------
# AR-005 개발용 수신기를 docker compose 없이 띄우기 (compose 플러그인이 없는 Mac · colima 용)
# - docker-compose.yml 과 같은 이미지 · 포트 · 설정
# - collector.yaml 은 bind mount 대신 docker cp 로 넣는다
#   => colima 는 /Users 만 VM 에 공유해서 외장 디스크(/Volumes/…) 파일은 mount 가 안 됨
# - 실행 : bash docker/otel/run-without-compose.sh up        # Jaeger + Collector
#          bash docker/otel/run-without-compose.sh jaeger    # Jaeger 만
#          bash docker/otel/run-without-compose.sh down      # 끄고 지우기
#----------------------------------------------------------------------
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"   # 이 파일이 있는 폴더 (collector.yaml 위치)
NETWORK=arag-otel                              # 두 컨테이너가 서로 이름(jaeger)으로 찾는 망
JAEGER_IMAGE=jaegertracing/jaeger:2.23.0
COLLECTOR_IMAGE=otel/opentelemetry-collector:0.167.0
ACTION="${1:-up}"

#----------------------------------------------------------------------
# Jaeger 올인원 — 화면 16686 · OTLP HTTP 4318 (망 안에서는 이름 jaeger)
#----------------------------------------------------------------------
start_jaeger() {
  docker network create $NETWORK >/dev/null 2>&1 || true
  docker rm -f arag-jaeger >/dev/null 2>&1 || true
  docker run -d --name arag-jaeger --network $NETWORK --network-alias jaeger \
    -p 16686:16686 -p 4318:4318 $JAEGER_IMAGE >/dev/null
  echo "*Jaeger 켬 : 화면 http://localhost:16686 · OTLP http://localhost:4318/v1/traces"
}

#----------------------------------------------------------------------
# Collector — 바깥 4319 로 받아 debug 로그 + Jaeger 로 전달
#----------------------------------------------------------------------
start_collector() {
  docker rm -f arag-otel-collector >/dev/null 2>&1 || true
  docker create --name arag-otel-collector --network $NETWORK -p 4319:4318 \
    $COLLECTOR_IMAGE --config=/etc/otelcol/config.yaml >/dev/null
  docker cp "$SCRIPT_DIR/collector.yaml" arag-otel-collector:/etc/otelcol/config.yaml   # 설정 파일 넣기
  docker start arag-otel-collector >/dev/null
  echo "*Collector 켬 : OTLP http://localhost:4319/v1/traces (로그: docker logs arag-otel-collector)"
}

#-------------------------------------------------------------------
if [ "$ACTION" = "up" ]; then
  start_jaeger
  start_collector
#-------------------------------------------------------------------
elif [ "$ACTION" = "jaeger" ]; then
  start_jaeger
#-------------------------------------------------------------------
elif [ "$ACTION" = "down" ]; then
  docker rm -f arag-otel-collector arag-jaeger >/dev/null 2>&1 || true
  docker network rm $NETWORK >/dev/null 2>&1 || true
  echo "*수신기 끔"
else
  echo "[error] 알 수 없는 동작: $ACTION (up | jaeger | down)"
  exit 1
fi
