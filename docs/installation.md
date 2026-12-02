# Installation

The host needs only **bash** and **Docker Engine with the Compose v2 plugin**. Everything else (Open5GS, UERANSIM,
Python stack, Java for TLC, OpenSSL) runs in images built by `deployment/build.sh`, natively for the host CPU
architecture (no emulation).

## 1. Requirements

| Resource | Minimum | Notes |
|---|---|---|
| CPU | 2 cores (paper host: 2 vCPU) | timing results depend on the CPU; more cores shorten builds |
| Memory available to Docker | 8 GiB | training in the management NF is limited to 3 GiB (`MGMT_MEM`) |
| Disk | 15 GiB free | images ≈ 7 GiB (runner 3.4 GB, management 2.2 GB, DEE 0.8 GB, 5GC 0.3 GB) + build cache |
| Docker | Engine ≥ 24, Compose ≥ 2.20, BuildKit | `docker info`, `docker compose version` |
| Kernel features (in the Docker host/VM) | `/dev/net/tun`, `NET_ADMIN`, iptables NAT | **not** required: kernel SCTP, GTP (gtp5g) |
| Network (first build) | GitHub (pinned sources), Ubuntu archive, PyPI, download.pytorch.org, Docker Hub (`ubuntu:24.04`) | see §5 for restricted networks |

`./run_framework.sh start` checks the Docker daemon, Compose, architecture, memory, disk and TUN/NET_ADMIN/iptables
before deploying and stops with an actionable message if one is missing.

## 2. Native Linux (validated: x86_64)

```bash
# Docker Engine from your distribution or https://docs.docker.com/engine/install/ ; then
sudo usermod -aG docker "$USER" && newgrp docker      # or run the scripts with sudo
git clone <repository-url> NWDAF-AIaaS && cd NWDAF-AIaaS
./run_framework.sh start
```

The first `start` runs `deployment/build.sh all`:

1. `nwdaf-base:noble` from `ubuntu:24.04` (falls back to `deployment/make_base.sh`, debootstrap, if no registry is
   reachable — this is how the paper host built it);
2. `nwdaf-tools` and the pinned sources: Open5GS `56ef0595`, UERANSIM `4f45e18f`, meson subprojects, the usrsctp
   patches (`deployment/5gc/fetch_sources.sh`), the 3GPP Rel-18 OpenAPI files (jdegre/5GC_APIs `117674b6`,
   `fetch_3gpp_apis.sh`) and the generated testbed configuration (`gen_configs.py`);
3. `nwdaf-5gc` (Open5GS with `-Dusrsctp=true`, UERANSIM with the usrsctp port), compiled natively;
4. `nwdaf-dee`, `nwdaf-mgmt-runtime` (PyTorch etc., pinned in `deployment/requirements-*.txt`), `nwdaf-mgmt`;
5. `nwdaf-runner` (management runtime + Docker CLI + Java + analysis/test packages).

Existing images are reused; `REBUILD=1 deployment/build.sh all` rebuilds them.

### aarch64 (ARM64)

The same procedure builds native arm64 images (`ubuntu:24.04` and the PyPI wheels exist for arm64; the Open5GS
library path is resolved per architecture). This path has **not** been validated by an execution; please report
results.

## 3. Windows 11 (WSL2)

The scripts are bash scripts that drive a Linux Docker engine. Use a WSL2 distribution (Ubuntu 24.04 recommended):

1. Install Docker Desktop and enable **Settings → Resources → WSL integration** for your distribution, *or* install
   Docker Engine inside the distribution (`apt install docker.io docker-compose-v2` and start `dockerd`).
2. Clone the repository **inside the Linux filesystem** (`~/NWDAF-AIaaS`, not `/mnt/c/...`): bind mounts from
   `/mnt/c` are slow and lose executable bits and LF line endings.
3. Run `./run_framework.sh start` from the WSL shell.

What was verified on 2026-12-02 (Windows 11, Docker Desktop 29.9 with the WSL2 backend, kernel 6.18): Docker
Desktop's Linux VM provides `/dev/net/tun`, `NET_ADMIN` and iptables, and the scripts ran from a clean clone inside an
Ubuntu 24.04 container that used Docker Desktop's engine through `/var/run/docker.sock` (the WSL integration of the
local distributions was disabled and was deliberately not changed). This exercises the same engine and the same Linux
user space as a WSL2 distribution with the integration enabled, but the WSL distribution path itself was not run.
See `docs/validation_report.md` for the results. Container IP addresses (10.55.0.0/24) are not routable from Windows
or from WSL distributions with Docker Desktop, which is why all checks and experiments run in the `nwdaf-runner`
container attached to the testbed network. The management API is also published on `https://127.0.0.1:8443`.

If the repository lives on a Docker *named volume* or inside another container (as in the validation above), bind
mounts must resolve on the engine host: mount the volume at its engine path (`/var/lib/docker/volumes/<v>/_data`).

## 4. Verifying the installation

```bash
./run_framework.sh start           # ends with "48/48 checks passed"
./run_framework.sh demo            # ~5 min of UE traffic, then NF_LOAD analytics
./run_framework.sh stop
./run_experiments.sh --profile smoke
```

## 5. Restricted networks

* HTTPS proxy: `HTTPS_PROXY=http://proxy:3128 ./run_framework.sh start` (passed to image builds).
* TLS-intercepting proxy for pip: `PIP_CA=/path/to/ca.pem` (BuildKit secret, not stored in images).
* No container registry: `sudo deployment/make_base.sh` (debootstrap) creates `nwdaf-base:noble`; the build then needs
  only the Ubuntu archive, GitHub and PyPI.
* PyTorch: the CPU-only wheel index is used by default (`TORCH_INDEX=https://download.pytorch.org/whl/cpu`). The
  paper images used the default PyPI wheel (CUDA build, CPU execution, 9.7 GB image):
  `TORCH_INDEX=https://pypi.org/simple REBUILD_RUNTIME=1 deployment/build.sh framework`.

## 6. Uninstalling

```bash
./run_framework.sh stop
./run_framework.sh reset                       # deletes the framework volumes (asks for confirmation)
docker image rm nwdaf-runner nwdaf-mgmt nwdaf-mgmt-runtime nwdaf-dee nwdaf-5gc nwdaf-tools nwdaf-base:noble
```
