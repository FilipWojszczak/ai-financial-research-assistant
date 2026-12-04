#!/usr/bin/env bash
# Create or restore the eval database <POSTGRES_DB>_eval (docs/specs/chat-golden-set-eval.md).
#
# Run on the host, not in the dev container: it needs the Docker CLI. The Postgres
# tools run inside the `db` service, so their version matches the pg17 server.
#
#   scripts/eval_snapshot.sh create           dump the dev DB to
#                                             eval-snapshots/eval-<today>.dump, then
#                                             restore it as <POSTGRES_DB>_eval
#   scripts/eval_snapshot.sh restore <file>   drop and recreate <POSTGRES_DB>_eval
#                                             from a dump file
#
# It never writes to the dev database and only ever drops <POSTGRES_DB>_eval.
set -euo pipefail

# docker compose finds the compose file from the repo root.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SNAPSHOT_DIR=eval-snapshots
PARTIAL_FILE=""

die() {
  echo "error: $*" >&2
  exit 1
}

usage() {
  echo "usage: $0 create | restore <file>" >&2
  exit 2
}

# -T: no pseudo-TTY, so the binary dump passes through stdout/stdin unchanged.
db_exec() {
  docker compose exec -T db "$@"
}

load_db_env() {
  # The db container's own environment, the one the server was initialised with.
  PG_USER=$(db_exec printenv POSTGRES_USER)
  DEV_DB=$(db_exec printenv POSTGRES_DB)
  EVAL_DB="${DEV_DB}_eval"
}

restore() {
  local file=$1 name
  [[ -f $file ]] || die "no such file: $file"
  name=$(basename "$file")
  # The name is stored as the database comment; keep it to plain characters.
  [[ $name =~ ^[A-Za-z0-9._-]+$ ]] || die "unsupported file name: $name"
  [[ $EVAL_DB == *_eval ]] || die "refusing to drop $EVAL_DB"

  echo "Recreating database $EVAL_DB from $file"
  # --force disconnects open sessions (e.g. a crashed eval run).
  db_exec dropdb -U "$PG_USER" --if-exists --force "$EVAL_DB"
  # template0, not the default template1: ParadeDB preinstalls its extensions and
  # their schemas (paradedb, tiger, topology) in template1, and the dump recreates
  # them, so a copy of template1 fails with 'schema "paradedb" already exists'.
  db_exec createdb -U "$PG_USER" --template=template0 "$EVAL_DB"
  # --no-owner: objects belong to the restoring user. --exit-on-error: a partial
  # restore must not look like a valid snapshot (the comment is set only after it).
  db_exec pg_restore -U "$PG_USER" -d "$EVAL_DB" --no-owner --exit-on-error <"$file"
  # psql interpolates :"db" (identifier) and :'name' (literal) only in input read
  # from stdin, not in -c, so the quoting is done by psql.
  db_exec psql -U "$PG_USER" -d "$EVAL_DB" -q -v ON_ERROR_STOP=1 \
    -v db="$EVAL_DB" -v name="$name" <<'SQL'
COMMENT ON DATABASE :"db" IS :'name';
SQL
  echo "Done: $EVAL_DB restored from $name"
}

create() {
  local file
  file="$SNAPSHOT_DIR/eval-$(date +%F).dump"
  if [[ -e $file ]]; then
    die "$file already exists; restore it with: $0 restore $file"
  fi
  mkdir -p "$SNAPSHOT_DIR"
  # Written under another name first, so a failed dump never looks complete.
  PARTIAL_FILE="$file.partial"
  trap 'rm -f "$PARTIAL_FILE"' EXIT

  echo "Dumping $DEV_DB to $file"
  # -Fc: custom format (compressed, read by pg_restore). pg_dump reads one MVCC
  # snapshot, so the API and workers can keep running.
  db_exec pg_dump -U "$PG_USER" -d "$DEV_DB" -Fc >"$PARTIAL_FILE"
  mv "$PARTIAL_FILE" "$file"
  trap - EXIT
  restore "$file"
}

case "${1:-}" in
  create)
    [[ $# -eq 1 ]] || usage
    load_db_env
    create
    ;;
  restore)
    [[ $# -eq 2 ]] || usage
    load_db_env
    restore "$2"
    ;;
  *)
    usage
    ;;
esac
