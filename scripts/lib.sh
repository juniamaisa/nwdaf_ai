# Shared helpers for run_framework.sh and run_experiments.sh (sourced, not executed).
# Everything runs through Docker: the host needs only bash and Docker Engine with the Compose plugin.
# shellcheck shell=bash

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P5="$ROOT/deployment/5gc"
SECRETS="$ROOT/deployment/secrets"

c_info() { printf '\033[1;34m[nwdaf]\033[0m %s\n' "$*"; }
c_ok()   { printf '\033[1;32m[ ok ]\033[0m %s\n' "$*"; }
c_warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
die()    { printf '\033[1;31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

# compose <project> <args...>: the validated Open5GS + UERANSIM + NWDAF-AIaaS definition (deployment/5gc)
compose() {
  local p=$1; shift
  NWDAF_PROJECT="$p" docker compose -p "$p" -f "$P5/compose.5gc.yaml" -f "$P5/compose.aiaas.yaml" \
    --profile ran --profile dee "$@"
}

project_running() {  # any container of the project up?
  [ -n "$(docker ps -q --filter "label=com.docker.compose.project=$1" 2>/dev/null)" ]
}

# ------------------------------------------------------------------------------------------------ environment
detect_environment() {
  command -v docker >/dev/null || die "docker CLI not found (install Docker Engine >= 24 or Docker Desktop)"
  docker info >/dev/null 2>&1 || die "Docker daemon not reachable (start Docker / Docker Desktop; on WSL2 enable the distro's WSL integration)"
  docker compose version >/dev/null 2>&1 || die "Docker Compose plugin missing (docker compose version)"
  HOST_ARCH=$(uname -m)
  DOCKER_ARCH=$(docker info --format '{{.Architecture}}')
  DOCKER_OS=$(docker info --format '{{.OperatingSystem}}')
  DOCKER_CPUS=$(docker info --format '{{.NCPU}}')
  DOCKER_MEM_GB=$(( $(docker info --format '{{.MemTotal}}') / 1073741824 ))
  CGROUP=$(docker info --format '{{.CgroupVersion}}')
  case "$DOCKER_ARCH" in
    x86_64|amd64) ARCH_STATUS="validated (paper host: x86_64)";;
    aarch64|arm64) ARCH_STATUS="native build supported, NOT validated by the reference experiments";;
    *) ARCH_STATUS="unsupported/unknown";;
  esac
  c_info "host $(uname -s) $HOST_ARCH | docker $DOCKER_OS $DOCKER_ARCH ($ARCH_STATUS) | ${DOCKER_CPUS} CPUs, ${DOCKER_MEM_GB} GiB, cgroup v$CGROUP"
  [ "$DOCKER_MEM_GB" -ge 6 ] || c_warn "less than 6 GiB of memory available to Docker; training may be killed (OOM)"
  local free_gb; free_gb=$(df -Pk "$ROOT" | awk 'NR==2{print int($4/1048576)}')
  [ "${free_gb:-0}" -ge 15 ] || c_warn "only ${free_gb} GiB free next to the repository (first build needs ~15 GiB)"
  case "$(uname -r)" in *microsoft*|*WSL*) c_info "WSL2 detected: keep the repository on the Linux filesystem (not /mnt/c)";; esac
}

# Capabilities the testbed needs inside the Docker VM/host: TUN device, NET_ADMIN, iptables NAT. SCTP is userspace.
check_capabilities() {
  docker run --rm --cap-add NET_ADMIN --device /dev/net/tun nwdaf-5gc:latest sh -c \
    'ip tuntap add name t0 mode tun && ip link del t0 && iptables -t nat -L >/dev/null' >/dev/null 2>&1 \
    || die "TUN/NET_ADMIN/iptables unavailable in containers: the userspace UPF and UE need /dev/net/tun (see docs/troubleshooting.md)"
  c_ok "TUN device, NET_ADMIN and iptables available in containers (kernel SCTP/GTP not required: usrsctp + userspace UPF)"
}

ensure_images() {
  bash "$ROOT/deployment/build.sh" all || die "image build failed (see output above; docs/troubleshooting.md)"
}

ensure_secrets() {
  if [ -f "$SECRETS/jwt_secret" ] && [ -f "$SECRETS/PKI_PROFILE_V3" ]; then
    # certificates are valid for 30 days: renew when less than one day is left
    if openssl x509 -checkend 86400 -noout -in "$SECRETS/nwdaf-aiaas.crt" >/dev/null 2>&1 \
       || docker run --rm -v "$SECRETS:$SECRETS:ro" nwdaf-tools:latest openssl x509 -checkend 86400 -noout -in "$SECRETS/nwdaf-aiaas.crt" >/dev/null 2>&1; then
      return
    fi
    c_warn "experimental certificates expire within a day: regenerating the PKI"; local force=--force
  fi
  if command -v openssl >/dev/null; then bash "$ROOT/deployment/gen_secrets.sh" ${force:-}
  else docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT:$ROOT" -w "$ROOT" nwdaf-tools:latest bash deployment/gen_secrets.sh ${force:-}
  fi
  c_ok "experimental PKI and credentials in deployment/secrets (generated locally, git-ignored)"
}

# run_py <project> <results-dir> <python args...>: run the Python orchestrator in the runner image, attached to the
# project's core network (10.55.0.0/24) and driving the host Docker daemon. The repository is mounted at its host path
# so that bind mounts created by docker compose from inside the runner resolve on the host.
run_py() {
  local p=$1 res=$2; shift 2
  mkdir -p "$res"
  local tty=(); [ -t 1 ] && tty=(-t)
  local sock_gid; sock_gid=$(docker run --rm -v /var/run/docker.sock:/s nwdaf-runner:latest stat -c %g /s)
  docker run --rm -i "${tty[@]}" --network "${p}_core5g" -u "$(id -u):$(id -g)" --group-add "$sock_gid" -e HOME=/tmp \
    -v /var/run/docker.sock:/var/run/docker.sock -v "$ROOT:$ROOT" -w "$ROOT" \
    -e NWDAF_PROJECT="$p" -e NWDAF_RESULTS="$res" -e NWDAF_MGMT_URL=https://10.55.0.40:8443 \
    -e NWDAF_RESTART="${NWDAF_RESTART:-no}" -e PYTHONPATH="$ROOT" ${NWDAF_WORKERS:+-e NWDAF_WORKERS="$NWDAF_WORKERS"} \
    nwdaf-runner:latest python "$@"
}

# run_py_offline <results-dir> <command...>: same image without the testbed network (tests, formal, analysis, L1
# experiments). The Docker socket is mounted only so that image identifiers can be recorded.
run_py_offline() {
  local res=$1; shift
  mkdir -p "$res"
  local sock_gid; sock_gid=$(docker run --rm -v /var/run/docker.sock:/s nwdaf-runner:latest stat -c %g /s)
  docker run --rm -i -v "$ROOT:$ROOT" -w "$ROOT" -u "$(id -u):$(id -g)" --group-add "$sock_gid" -e HOME=/tmp \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -e NWDAF_RESULTS="$res" -e PYTHONPATH="$ROOT" -e TLC_WORKERS="${TLC_WORKERS:-2}" nwdaf-runner:latest "$@"
}

# wait_until <timeout_s> <description> <command...>: bounded readiness polling (no fixed sleeps)
wait_until() {
  local t=$1 what=$2; shift 2
  local end=$((SECONDS + t))
  until "$@" >/dev/null 2>&1; do
    [ $SECONDS -ge $end ] && { c_warn "timeout after ${t}s: $what"; return 1; }
    sleep 2
  done
  c_ok "$what"
}

# dx <project> <service> <cmd>: command inside a testbed container (curl, ping, ip are available in nwdaf-5gc)
dx() { local p=$1 s=$2; shift 2; docker exec "$p-$s-1" sh -c "$*"; }

nrf_registered() {  # <project> <NF type>: NFManagement list filtered by type (TS 29.510; discovery would apply
  # the profile's allowedNfTypes to the requester type, e.g. the Open5GS AMF does not allow UPF requesters)
  dx "$1" upf "curl -s --http2-prior-knowledge 'http://10.55.0.10:7777/nnrf-nfm/v1/nf-instances?nf-type=$2'" \
    | grep -q '"totalItemCount":[1-9]'
}

# Start the testbed of project <p> and wait for every readiness condition.
start_testbed() {
  local p=$1
  c_info "starting data store, NRF and 5G core NFs (project $p)"
  compose "$p" up -d mongo nrf ausf udm udr pcf nssf bsf smf amf upf dn || die "compose up failed"
  wait_until 120 "NRF answering on SBI (HTTP/2, 10.55.0.10:7777)" \
    dx "$p" upf "curl -sf --http2-prior-knowledge -o /dev/null http://10.55.0.10:7777/nnrf-nfm/v1/nf-instances" || return 1
  local nf; for nf in AMF SMF AUSF UDM UDR PCF NSSF BSF; do
    wait_until 120 "NRF registration of $nf" nrf_registered "$p" "$nf" || return 1
  done
  wait_until 90 "PFCP association SMF-UPF" sh -c "docker logs $p-smf-1 2>&1 | grep -q 'PFCP associated'" || return 1
  c_info "starting NWDAF-AIaaS management NF and DEE sidecar (UPF network namespace)"
  compose "$p" up -d nwdaf-aiaas dee-upf || die "compose up (nwdaf-aiaas, dee-upf) failed"
  wait_until 180 "NWDAF-AIaaS registered in the NRF as NWDAF (nnwdaf-analyticsinfo)" nrf_registered "$p" NWDAF || return 1
  wait_until 180 "DEE agent healthy and manager discovered through the NRF" \
    dx "$p" upf "curl -sf http://127.0.0.1:9000/health && curl -sf http://127.0.0.1:9000/manager" || return 1
  c_info "starting UERANSIM gNB and UE"
  compose "$p" up -d gnb ue || die "compose up (gnb, ue) failed"
  wait_until 90 "NG Setup gNB-AMF (NGAP over userspace SCTP)" sh -c "docker logs $p-gnb-1 2>&1 | grep -q 'NG Setup procedure is successful'" || return 1
  wait_until 90 "UE registration" sh -c "docker logs $p-ue-1 2>&1 | grep -q 'Initial Registration is successful'" || return 1
  wait_until 90 "PDU session established (uesimtun0)" dx "$p" ue "ip -4 -o addr show uesimtun0 | grep -q 10.45." || return 1
  wait_until 60 "user plane UE -> UPF -> DN (ping over GTP-U)" dx "$p" ue "ping -I uesimtun0 -c 3 -W 2 10.56.0.10" || return 1
}
