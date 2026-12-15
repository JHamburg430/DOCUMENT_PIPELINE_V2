#!/usr/bin/env bash
set -euo pipefail

# Run the canary capture in the already-built API image while keeping the host
# dependency surface to Docker, Git, and coreutils. Secret values are inherited
# by environment-variable name and never placed in docker argv.

usage() {
  echo "usage: $0 --run-id UUID --document-id UUID --version-id UUID --corpus-id ID --backup-root ABSOLUTE_PATH --model-provenance ABSOLUTE_JSON [--bm25-enabled]" >&2
  exit 2
}

run_id=""
document_id=""
version_id=""
corpus_id=""
backup_root=""
model_provenance=""
bm25_enabled=0
while (($#)); do
  case "$1" in
    --run-id|--document-id|--version-id|--corpus-id|--backup-root|--model-provenance)
      (($# >= 2)) || usage
      case "$1" in
        --run-id) run_id="$2" ;;
        --document-id) document_id="$2" ;;
        --version-id) version_id="$2" ;;
        --corpus-id) corpus_id="$2" ;;
        --backup-root) backup_root="$2" ;;
        --model-provenance) model_provenance="$2" ;;
      esac
      shift 2
      ;;
    --bm25-enabled)
      bm25_enabled=1
      shift
      ;;
    *) usage ;;
  esac
done

[[ -n "$run_id" && -n "$document_id" && -n "$version_id" && -n "$corpus_id" ]] || usage
[[ "$backup_root" = /* && "$model_provenance" = /* ]] || usage
[[ ! -e "$backup_root" ]] || { echo "backup root already exists: $backup_root" >&2; exit 2; }
[[ -f "$model_provenance" ]] || { echo "model provenance is not a file: $model_provenance" >&2; exit 2; }

required_secret_env=(
  BACKUP_POSTGRES_DSN BACKUP_REDIS_URL BACKUP_QDRANT_URL
  BACKUP_MINIO_ENDPOINT BACKUP_MINIO_ACCESS_KEY BACKUP_MINIO_SECRET_KEY
)
for name in "${required_secret_env[@]}"; do
  [[ -n "${!name:-}" ]] || { echo "required environment variable is unset: $name" >&2; exit 2; }
done
required_compose_env=(
  MANUALS_REDIS_VOLUME_NAME MANUALS_PROMETHEUS_VOLUME_NAME MANUALS_GRAFANA_VOLUME_NAME
)
for name in "${required_compose_env[@]}"; do
  [[ -n "${!name:-}" ]] || { echo "required Compose environment variable is unset: $name" >&2; exit 2; }
done

script_path="$(readlink -f "${BASH_SOURCE[0]}")"
manuals_root="$(readlink -f "$(dirname "$script_path")/../..")"
workspace_root="$(readlink -f "$manuals_root/..")"
compose_file="${BACKUP_COMPOSE_FILE:-$manuals_root/infra/compose/docker-compose.yml}"
compose_file="$(readlink -f "$compose_file")"
compose_project="${BACKUP_COMPOSE_PROJECT:-compose}"
backup_parent="$(readlink -f "$(dirname "$backup_root")")"
model_provenance="$(readlink -f "$model_provenance")"

[[ -f "$compose_file" ]] || { echo "compose file is not a file: $compose_file" >&2; exit 2; }
[[ -d "$backup_parent" ]] || { echo "backup parent is not a directory: $backup_parent" >&2; exit 2; }
case "$backup_root/" in
  "$workspace_root"/*) echo "backup root must be outside the source workspace" >&2; exit 2 ;;
esac
model_mount=()
case "$model_provenance" in
  "$workspace_root"/*) ;;
  *)
    model_mount=(--volume "$model_provenance:$model_provenance:ro")
    ;;
esac

compose=(docker compose --file "$compose_file" --project-name "$compose_project")
# Compose's service-name positional filter can return historical containers on
# this host. Select the canonical API by its full Compose identity instead of
# trusting that positional filter; this prevents a restore capture from
# binding to the wrong application or release.
mapfile -t api_ids < <(
  docker ps --all \
    --filter "label=com.docker.compose.project=$compose_project" \
    --filter 'label=com.docker.compose.service=api' \
    --filter 'label=com.docker.compose.container-number=1' \
    --filter 'label=com.docker.compose.oneoff=False' \
    --format '{{.ID}}' \
    | sed '/^[[:space:]]*$/d'
)
[[ ${#api_ids[@]} -eq 1 ]] || { echo "expected exactly one canonical API container, found ${#api_ids[@]}" >&2; exit 2; }
api_id="${api_ids[0]}"

label() { docker inspect --format "{{ index .Config.Labels \"$1\" }}" "$api_id"; }
[[ "$(label com.docker.compose.project)" == "$compose_project" ]] || { echo "API container project label mismatch" >&2; exit 2; }
[[ "$(label com.docker.compose.service)" == "api" ]] || { echo "API container service label mismatch" >&2; exit 2; }
[[ "$(label com.docker.compose.container-number)" == "1" ]] || { echo "API container is not canonical container-number=1" >&2; exit 2; }
[[ "$(label com.docker.compose.oneoff)" != "True" && "$(label com.docker.compose.oneoff)" != "true" ]] || { echo "API container is a one-off" >&2; exit 2; }
api_image="$(docker inspect --format '{{.Image}}' "$api_id")"
[[ "$api_image" == sha256:* ]] || { echo "API container image identity is not immutable" >&2; exit 2; }

network_name="${compose_project}_default"
[[ "$(docker network inspect --format '{{ index .Labels "com.docker.compose.project" }}' "$network_name")" == "$compose_project" ]] || { echo "compose network project label mismatch" >&2; exit 2; }
[[ "$(docker network inspect --format '{{ index .Labels "com.docker.compose.network" }}' "$network_name")" == "default" ]] || { echo "compose default network label mismatch" >&2; exit 2; }

source_revision="$(git -C "$workspace_root" rev-parse --verify HEAD)"
socket_gid="$(stat -c '%g' /var/run/docker.sock)"
operator_env=(
  --env BACKUP_POSTGRES_DSN --env BACKUP_REDIS_URL --env BACKUP_QDRANT_URL
  --env BACKUP_MINIO_ENDPOINT --env BACKUP_MINIO_ACCESS_KEY --env BACKUP_MINIO_SECRET_KEY
  --env MANUALS_REDIS_VOLUME_NAME --env MANUALS_PROMETHEUS_VOLUME_NAME --env MANUALS_GRAFANA_VOLUME_NAME
  --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1
)
[[ -z "${BACKUP_QDRANT_API_KEY:-}" ]] || operator_env+=(--env BACKUP_QDRANT_API_KEY)

capture_args=(
  --run-id "$run_id" --document-id "$document_id" --version-id "$version_id"
  --corpus-id "$corpus_id" --backup-root "$backup_root"
  --source-root "$manuals_root" --compose-file "$compose_file"
  --compose-project "$compose_project" --model-provenance "$model_provenance"
  --postgres-tools-mode compose-exec --source-revision "$source_revision"
)
((bm25_enabled == 0)) || capture_args+=(--bm25-enabled)

echo "operator_wrapper_sha256=$(sha256sum "$script_path" | awk '{print $1}')"
echo "capture_runner_sha256=$(sha256sum "$manuals_root/scripts/maintenance/capture_canary_backup.py" | awk '{print $1}')"
exec docker run --rm \
  --network "$network_name" \
  --user "$(id -u):$(id -g)" --group-add "$socket_gid" \
  --volume /var/run/docker.sock:/var/run/docker.sock \
  --volume /usr/bin/docker:/usr/bin/docker:ro \
  --volume /usr/libexec/docker/cli-plugins:/usr/libexec/docker/cli-plugins:ro \
  --volume "$workspace_root:$workspace_root:ro" \
  --volume "$backup_parent:$backup_parent:rw" \
  "${model_mount[@]}" \
  "${operator_env[@]}" \
  --entrypoint python \
  "$api_image" \
  "$manuals_root/scripts/maintenance/capture_canary_backup.py" "${capture_args[@]}"
