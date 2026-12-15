#!/usr/bin/env bash
set -euo pipefail

# Run runtime-volume evidence capture in the immutable image of the canonical
# API container. The host needs Docker/coreutils only; psycopg comes from the
# application image. Secret values remain in read-only files.

usage() {
  echo "usage: $0 --spec ABSOLUTE_JSON [--output-dir ABSOLUTE_PATH --apply --accept-plan-sha256 SHA256]" >&2
  exit 2
}

spec=""
output_dir=""
apply=0
accepted_sha=""
while (($#)); do
  case "$1" in
    --spec)
      (($# >= 2)) || usage
      spec="$2"
      shift 2
      ;;
    --output-dir)
      (($# >= 2)) || usage
      output_dir="$2"
      shift 2
      ;;
    --accept-plan-sha256)
      (($# >= 2)) || usage
      accepted_sha="$2"
      shift 2
      ;;
    --apply)
      apply=1
      shift
      ;;
    *) usage ;;
  esac
done

[[ "$spec" = /* && -f "$spec" && ! -L "$spec" ]] || usage
for name in MANUALS_REDIS_VOLUME_NAME MANUALS_PROMETHEUS_VOLUME_NAME MANUALS_GRAFANA_VOLUME_NAME; do
  [[ -n "${!name:-}" ]] || {
    echo "required Compose environment variable is unset: $name" >&2
    exit 2
  }
done
if ((apply)); then
  [[ "$output_dir" = /* && -n "$accepted_sha" ]] || usage
  [[ "$accepted_sha" =~ ^[0-9a-f]{64}$ ]] || usage
else
  [[ -z "$output_dir" && -z "$accepted_sha" ]] || usage
fi

script_path="$(readlink -f "${BASH_SOURCE[0]}")"
manuals_root="$(readlink -f "$(dirname "$script_path")/../..")"
workspace_root="$(readlink -f "$manuals_root/..")"
compose_file="${RUNTIME_VOLUME_COMPOSE_FILE:-$manuals_root/infra/compose/docker-compose.yml}"
compose_file="$(readlink -f "$compose_file")"
compose_project="${RUNTIME_VOLUME_COMPOSE_PROJECT:-compose}"
spec="$(readlink -f "$spec")"

[[ -f "$compose_file" ]] || { echo "Compose file is missing: $compose_file" >&2; exit 2; }

extra_mounts=()
case "$spec" in
  "$workspace_root"/*) ;;
  *) extra_mounts+=(--volume "$spec:$spec:ro") ;;
esac

capture_args=(--spec "$spec")
operator_env=(--env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1)
if ((apply)); then
  [[ ! -e "$output_dir" ]] || { echo "output directory already exists: $output_dir" >&2; exit 2; }
  raw_output_parent="$(dirname "$output_dir")"
  [[ -d "$raw_output_parent" && ! -L "$raw_output_parent" ]] || {
    echo "output parent must be an existing real directory" >&2
    exit 2
  }
  output_parent="$(readlink -f "$raw_output_parent")"
  case "$output_dir/" in
    "$workspace_root"/*) echo "evidence output must be outside the source workspace" >&2; exit 2 ;;
  esac

  redis_secret="${MANUALS_RAG_REDIS_PASSWORD_FILE:-}"
  postgres_secret="${MANUALS_RAG_POSTGRES_DSN_FILE:-}"
  [[ "$redis_secret" = /* && "$postgres_secret" = /* ]] || {
    echo "MANUALS_RAG_REDIS_PASSWORD_FILE and MANUALS_RAG_POSTGRES_DSN_FILE must be absolute" >&2
    exit 2
  }
  [[ -f "$redis_secret" && ! -L "$redis_secret" ]] || {
    echo "Redis secret file is missing or symlinked" >&2
    exit 2
  }
  [[ -f "$postgres_secret" && ! -L "$postgres_secret" ]] || {
    echo "PostgreSQL secret file is missing or symlinked" >&2
    exit 2
  }
  redis_secret="$(readlink -f "$redis_secret")"
  postgres_secret="$(readlink -f "$postgres_secret")"
  for secret in "$redis_secret" "$postgres_secret"; do
    [[ -f "$secret" && ! -L "$secret" ]] || { echo "secret file is missing or symlinked" >&2; exit 2; }
    mode="$(stat -c '%a' "$secret")"
    (( (8#$mode & 077) == 0 )) || { echo "secret file must be mode 0600 or stricter" >&2; exit 2; }
  done

  extra_mounts+=(
    --volume "$output_parent:$output_parent:rw"
    --volume "$redis_secret:/run/secrets/runtime-volume-redis-password:ro"
    --volume "$postgres_secret:/run/secrets/runtime-volume-postgres-dsn:ro"
  )
  operator_env+=(
    --env MANUALS_RAG_REDIS_PASSWORD_FILE=/run/secrets/runtime-volume-redis-password
    --env MANUALS_RAG_POSTGRES_DSN_FILE=/run/secrets/runtime-volume-postgres-dsn
  )
  capture_args+=(
    --output-dir "$output_dir"
    --apply
    --accept-plan-sha256 "$accepted_sha"
  )
fi

compose=(docker compose --file "$compose_file" --project-name "$compose_project")
mapfile -t api_ids < <("${compose[@]}" ps --all --quiet api | sed '/^[[:space:]]*$/d')
[[ ${#api_ids[@]} -eq 1 ]] || {
  echo "expected exactly one canonical API container, found ${#api_ids[@]}" >&2
  exit 2
}
api_id="${api_ids[0]}"
label() { docker inspect --format "{{ index .Config.Labels \"$1\" }}" "$api_id"; }
[[ "$(label com.docker.compose.project)" == "$compose_project" ]] || {
  echo "API container project label mismatch" >&2
  exit 2
}
[[ "$(label com.docker.compose.service)" == "api" ]] || {
  echo "API container service label mismatch" >&2
  exit 2
}
[[ "$(label com.docker.compose.container-number)" == "1" ]] || {
  echo "API container is not canonical container-number=1" >&2
  exit 2
}
[[ "$(label com.docker.compose.oneoff)" != "True" && "$(label com.docker.compose.oneoff)" != "true" ]] || {
  echo "API container is a one-off" >&2
  exit 2
}
api_image="$(docker inspect --format '{{.Image}}' "$api_id")"
[[ "$api_image" == sha256:* ]] || { echo "API image identity is not immutable" >&2; exit 2; }

network_name="${compose_project}_default"
[[ "$(docker network inspect --format '{{ index .Labels "com.docker.compose.project" }}' "$network_name")" == "$compose_project" ]] || {
  echo "Compose network project label mismatch" >&2
  exit 2
}
[[ "$(docker network inspect --format '{{ index .Labels "com.docker.compose.network" }}' "$network_name")" == "default" ]] || {
  echo "Compose default network label mismatch" >&2
  exit 2
}

socket_gid="$(stat -c '%g' /var/run/docker.sock)"
echo "operator_wrapper_sha256=$(sha256sum "$script_path" | awk '{print $1}')" >&2
echo "capture_runner_sha256=$(sha256sum "$manuals_root/scripts/maintenance/capture_runtime_volume_evidence.py" | awk '{print $1}')" >&2
exec docker run --rm \
  --network "$network_name" \
  --read-only --security-opt no-new-privileges:true --cap-drop ALL \
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=256m \
  --user "$(id -u):$(id -g)" --group-add "$socket_gid" \
  --volume /var/run/docker.sock:/var/run/docker.sock \
  --volume /usr/bin/docker:/usr/bin/docker:ro \
  --volume /usr/libexec/docker/cli-plugins:/usr/libexec/docker/cli-plugins:ro \
  --volume "$workspace_root:$workspace_root:ro" \
  "${extra_mounts[@]}" \
  "${operator_env[@]}" \
  --entrypoint python \
  "$api_image" \
  "$manuals_root/scripts/maintenance/capture_runtime_volume_evidence.py" "${capture_args[@]}"
