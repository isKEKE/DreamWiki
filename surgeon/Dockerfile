# DreamWiki v4.2 — Decoupled Clean-Room Deep Dream Surgeon Capability Image
#
# Isolation guarantees (CD-02, CD-03, R6):
#   - Non-root user (`surgeon`) with isolated `/tmp/surgeon_home` and `/workspace`.
#   - `AGY_DISABLE_HOST_HOOKS=1` prevents any personal memory Hook self-injection.
#   - Pre-installs git, python3, ripgrep, openssh-client, and read-only `dreamwiki-ro` CLI.
#   - Optional `SURGEON_AGENT_INSTALL_CMD` installs Linux `agy` (default Claude Opus 5.5 pool)
#     or pluggable `pi` / `codex` CLI without baking any personal credentials or hooks into the image.
#
# Build examples:
#   docker build -f surgeon/Dockerfile -t dreamwiki-surgeon:latest .
#   docker build -f surgeon/Dockerfile \
#     --build-arg SURGEON_AGENT_INSTALL_CMD="curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- --dir /usr/local/bin" \
#     -t dreamwiki-surgeon:latest .
#   docker build -f surgeon/Dockerfile \
#     --build-arg SURGEON_AGENT_INSTALL_CMD="npm install -g @openai/codex" \
#     -t dreamwiki-surgeon:latest .

ARG BASE_IMAGE=node:22-slim
FROM ${BASE_IMAGE}

ARG APT_MIRROR=""
ARG SURGEON_AGENT_INSTALL_CMD=""

RUN set -eux; \
    if [ -n "$APT_MIRROR" ]; then \
      find /etc/apt -type f \( -name '*.list' -o -name '*.sources' \) -exec sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" {} +; \
    fi; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      openssh-client \
      python3 \
      ripgrep; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd --system surgeon; \
    useradd --system --gid surgeon --home-dir /tmp/surgeon_home --shell /bin/bash surgeon; \
    mkdir -p /opt/surgeon/skills/deep-dream /workspace /tmp/surgeon_home/.config /tmp/surgeon_home/.cache /tmp/surgeon_home/.local/bin; \
    if [ -n "$SURGEON_AGENT_INSTALL_CMD" ]; then \
      bash -lc "$SURGEON_AGENT_INSTALL_CMD"; \
      if [ -f /root/.local/bin/agy ] && [ ! -e /usr/local/bin/agy ]; then \
        mv /root/.local/bin/agy /usr/local/bin/agy; \
      fi; \
      if [ -f /usr/local/bin/agy ]; then \
        chmod 0755 /usr/local/bin/agy; \
      fi; \
    fi

COPY surgeon/tools_cli.py /opt/surgeon/tools_cli.py
COPY surgeon/skills/deep-dream/SKILL.md /opt/surgeon/skills/deep-dream/SKILL.md

RUN chmod +x /opt/surgeon/tools_cli.py && \
    ln -sf /opt/surgeon/tools_cli.py /usr/local/bin/dreamwiki-ro && \
    chown -R surgeon:surgeon /opt/surgeon /workspace /tmp/surgeon_home

ENV HOME=/tmp/surgeon_home \
    PATH="/tmp/surgeon_home/.local/bin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    XDG_CONFIG_HOME=/tmp/surgeon_home/.config \
    XDG_CACHE_HOME=/tmp/surgeon_home/.cache \
    AGY_DISABLE_HOST_HOOKS=1 \
    DREAMWIKI_SURGEON_CLEAN_ROOM=1 \
    SURGEON_SKILL_PATH=/opt/surgeon/skills/deep-dream/SKILL.md \
    NO_COLOR=1

USER surgeon
WORKDIR /workspace

CMD ["dreamwiki-ro", "--help"]
