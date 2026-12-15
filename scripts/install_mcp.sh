#!/usr/bin/env bash
# Register this project's MCP servers for Claude Code (local scope: stored in
# ~/.claude.json for this directory only, never in the repo, since they carry secrets).
#
#   postgres  Postgres MCP Pro (crystaldba/postgres-mcp), --access-mode=restricted:
#             read-only transactions with an execution-time limit, on the dev database.
#   langfuse  langfuse-mcp (avivsinai/langfuse-mcp), --read-only: traces,
#             observations, sessions, exceptions, scores; no prompt/dataset writes.
#
# Run it in the dev container, where Claude Code runs and the `db` host resolves:
#
#   scripts/install_mcp.sh
#
# Safe to re-run (each server is removed before being added again), e.g. after
# changing credentials in .env. Restart Claude Code afterwards.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# postgres-mcp is installed from a pinned upstream commit, not PyPI: the latest release
# (0.3.0) pins pglast==7.2.0, which is no longer on PyPI, so uv falls back to 0.1.0,
# which crashes with current `mcp`. Bump the commit deliberately.
POSTGRES_MCP_SOURCE="git+https://github.com/crystaldba/postgres-mcp@03c9b31684c178dff0a4139811626411083cebf6"
LANGFUSE_MCP_VERSION="0.14.0"

# Read the values through the app's own Settings: `source .env` would expand `$` and
# split on spaces or `&` in a password. Nothing is removed until this succeeds, so a
# missing setting leaves the registered servers in place.
server_env=$(uv run python -I -c '
import sys

from financial_assistant.core.config import get_settings

settings = get_settings()
public_key = settings.langfuse_public_key
secret = settings.langfuse_secret_key
secret_key = secret.get_secret_value() if secret else None
if {public_key, secret_key} & {None, "", "change-me"}:
    sys.exit("error: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env")

# The same URL as the app uses, without the SQLAlchemy driver suffix.
url = settings.database_url.replace("postgresql+psycopg://", "postgresql://", 1)
print(f"DATABASE_URI={url}")
print(f"LANGFUSE_PUBLIC_KEY={public_key}")
print(f"LANGFUSE_SECRET_KEY={secret_key}")
print(f"LANGFUSE_HOST={settings.langfuse_base_url}")
')
mapfile -t env_vars <<<"$server_env"

remove_server() {
  claude mcp remove --scope local "$1" >/dev/null 2>&1 || true
}

# -e puts the secrets in the arguments of `claude mcp add`, so they are briefly visible
# in the container's process list. `add-json -` would read them from stdin, but Claude
# Code refuses that when the script is run from inside a session.
remove_server postgres
claude mcp add --scope local postgres \
  -e "${env_vars[0]}" \
  -- uvx --from "$POSTGRES_MCP_SOURCE" postgres-mcp --access-mode=restricted

remove_server langfuse
claude mcp add --scope local langfuse \
  -e "${env_vars[1]}" -e "${env_vars[2]}" -e "${env_vars[3]}" \
  -- uvx "langfuse-mcp==$LANGFUSE_MCP_VERSION" --read-only

claude mcp list
