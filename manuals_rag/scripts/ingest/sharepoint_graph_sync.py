#!/usr/bin/env python3
"""Synchronize a SharePoint document-library folder through Microsoft Graph.

This connector deliberately keeps cloud synchronization separate from the
Manuals RAG API.  Graph delta state is persisted locally; only changed PDFs
are downloaded and sent through the existing upload/ingest API.  Credentials
are read from environment variables and are never written to the state file.

Required environment variables:
  SHAREPOINT_TENANT_ID, SHAREPOINT_CLIENT_ID,
  SHAREPOINT_CLIENT_SECRET, SHAREPOINT_SITE_HOSTNAME,
  SHAREPOINT_SITE_PATH, SHAREPOINT_FOLDER_PATH

The app should use application ``Sites.Selected`` and have a read grant on the
target site.  The API token is separate: ``MANUALS_RAG_AUTH_TOKEN``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib import error, parse, request

try:  # Script execution from this directory.
    from ingest_sharepoint_folder import ingest_document, upload_document
except ImportError:  # Package/imported test execution.
    from scripts.ingest.ingest_sharepoint_folder import ingest_document, upload_document


GRAPH_ROOT = "https://graph.microsoft.com/v1.0"
PDF_SUFFIX = ".pdf"
STATE_VERSION = 1


class GraphError(RuntimeError):
    """A bounded Graph request failure with status and response details."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Graph HTTP {status}: {message}")
        self.status = status


def _json_request(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    method: str = "GET",
    timeout: float = 60.0,
) -> Any:
    req = request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise GraphError(exc.code, detail) from exc
    return json.loads(raw.decode("utf-8")) if raw else {}


class GraphClient:
    """Small dependency-free Graph client suitable for deterministic tests."""

    def __init__(self, tenant_id: str, client_id: str, client_secret: str, *, timeout: float = 60.0) -> None:
        self.tenant_id = tenant_id
        self.client_id = client_id
        self.client_secret = client_secret
        self.timeout = timeout
        self._token: str | None = None

    def token(self) -> str:
        if self._token:
            return self._token
        body = parse.urlencode(
            {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": "https://graph.microsoft.com/.default",
                "grant_type": "client_credentials",
            }
        ).encode()
        payload = _json_request(
            f"https://login.microsoftonline.com/{parse.quote(self.tenant_id, safe='')}/oauth2/v2.0/token",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=body,
            method="POST",
            timeout=self.timeout,
        )
        token = payload.get("access_token")
        if not token:
            raise RuntimeError("Entra token response did not contain access_token")
        self._token = str(token)
        return self._token

    def json(self, path_or_url: str) -> dict[str, Any]:
        url = path_or_url if path_or_url.startswith("http") else GRAPH_ROOT + path_or_url
        return _json_request(url, headers={"Authorization": f"Bearer {self.token()}"}, timeout=self.timeout)

    def bytes(self, url: str) -> bytes:
        req = request.Request(url, headers={"Authorization": f"Bearer {self.token()}"})
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                return response.read()
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise GraphError(exc.code, detail) from exc


def _encoded_path(value: str) -> str:
    return "/".join(parse.quote(part, safe="") for part in value.strip("/").split("/") if part)


def _state_default() -> dict[str, Any]:
    return {"version": STATE_VERSION, "drive_id": None, "root_item_id": None, "delta_link": None, "items": {}}


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _state_default()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != STATE_VERSION or not isinstance(payload.get("items"), dict):
        raise ValueError(f"Unsupported or invalid SharePoint state file: {path}")
    return payload


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _item_path(item: dict[str, Any], folder_path: str) -> str:
    parent = str((item.get("parentReference") or {}).get("path") or "")
    marker = ":/" in parent
    parent_relative = parent.split(":/", 1)[1].strip("/") if marker else ""
    name = str(item.get("name") or "")
    # Graph parent paths include the folder path; strip it to make the state
    # portable when the configured folder is renamed in the library.
    configured = folder_path.strip("/")
    if configured and parent_relative.casefold().startswith(configured.casefold()):
        parent_relative = parent_relative[len(configured):].strip("/")
    return str(PurePosixPath(parent_relative, name))


def _is_changed(item: dict[str, Any], previous: dict[str, Any] | None) -> bool:
    if previous is None:
        return True
    return any(item.get(key) != previous.get(key) for key in ("eTag", "cTag", "size", "lastModifiedDateTime"))


def _download_item(client: GraphClient, drive_id: str, item_id: str, item: dict[str, Any]) -> bytes:
    """Download through Graph first, falling back to the item pre-auth URL.

    The Graph ``/content`` endpoint keeps the request on the authenticated
    Graph route and avoids intermittent 502s observed from the SharePoint
    pre-authenticated download gateway.  The fallback preserves compatibility
    with tenants/proxies where ``/content`` redirects are not usable.
    """
    content_url = f"{GRAPH_ROOT}/drives/{parse.quote(drive_id, safe='')}/items/{parse.quote(item_id, safe='')}/content"
    download_url = str(item.get("@microsoft.graph.downloadUrl") or "")
    try:
        return client.bytes(content_url)
    except (GraphError, OSError):
        if not download_url:
            raise
        return client.bytes(download_url)


def resolve_target(client: GraphClient, hostname: str, site_path: str, folder_path: str) -> tuple[str, str]:
    site = client.json(f"/sites/{hostname}:/{_encoded_path(site_path)}")
    site_id = str(site["id"])
    drive = client.json(f"/sites/{parse.quote(site_id, safe='')}/drive")
    drive_id = str(drive["id"])
    if folder_path.strip("/"):
        folder = client.json(f"/drives/{parse.quote(drive_id, safe='')}/root:/{_encoded_path(folder_path)}")
        return drive_id, str(folder["id"])
    root = client.json(f"/drives/{parse.quote(drive_id, safe='')}/root")
    return drive_id, str(root["id"])


def collect_delta(
    client: GraphClient,
    drive_id: str,
    root_item_id: str,
    previous_delta: str | None,
    *,
    max_items: int | None = None,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    if previous_delta:
        url = previous_delta
    else:
        url = f"/drives/{parse.quote(drive_id, safe='')}/items/{parse.quote(root_item_id, safe='')}/delta"
    items: list[dict[str, Any]] = []
    reset = False
    while url:
        try:
            page = client.json(url)
        except GraphError as exc:
            if previous_delta and exc.status == 410:
                reset = True
                items, delta_link, _ = collect_delta(client, drive_id, root_item_id, None, max_items=max_items)
                return items, delta_link, reset
            raise
        for item in page.get("value", []):
            items.append(item)
            if max_items and len(items) >= max_items:
                return items, page.get("@odata.deltaLink"), reset
        url = page.get("@odata.nextLink")
        delta_link = page.get("@odata.deltaLink")
    return items, delta_link, reset


def sync_once(
    client: GraphClient,
    state: dict[str, Any],
    *,
    hostname: str,
    site_path: str,
    folder_path: str,
    api_base: str,
    api_token: str,
    corpus_id: str,
    dry_run: bool = False,
    max_items: int | None = None,
    downloader: Callable[[dict[str, Any]], bytes] | None = None,
) -> dict[str, Any]:
    drive_id, root_item_id = resolve_target(client, hostname, site_path, folder_path)
    items, delta_link, reset = collect_delta(client, drive_id, root_item_id, state.get("delta_link"), max_items=max_items)
    previous_items = state.setdefault("items", {})
    summary: dict[str, Any] = {"drive_id": drive_id, "root_item_id": root_item_id, "enumerated": len(items), "uploaded": [], "skipped_unchanged": [], "skipped_non_pdf": [], "deleted": [], "failed": [], "delta_reset": reset, "dry_run": dry_run}
    for item in items:
        item_id = str(item.get("id") or "")
        if not item_id:
            continue
        if item.get("deleted") is not None:
            if item_id in previous_items:
                previous_items.pop(item_id, None)
                summary["deleted"].append(item_id)
            continue
        if item.get("folder") is not None:
            continue
        relative = _item_path(item, folder_path)
        if not relative.lower().endswith(PDF_SUFFIX):
            summary["skipped_non_pdf"].append(relative)
            previous_items[item_id] = {"relative_path": relative, "eTag": item.get("eTag"), "cTag": item.get("cTag"), "size": item.get("size"), "lastModifiedDateTime": item.get("lastModifiedDateTime"), "source_url": (item.get("webUrl"))}
            continue
        prior = previous_items.get(item_id)
        if not _is_changed(item, prior):
            summary["skipped_unchanged"].append(relative)
            continue
        record = {"relative_path": relative, "eTag": item.get("eTag"), "cTag": item.get("cTag"), "size": item.get("size"), "lastModifiedDateTime": item.get("lastModifiedDateTime"), "source_url": item.get("webUrl")}
        try:
            if not dry_run:
                content = (downloader(item) if downloader else _download_item(client, drive_id, item_id, item))
                with tempfile.NamedTemporaryFile(suffix=".pdf") as temporary:
                    temporary.write(content)
                    temporary.flush()
                    document = upload_document(api_base, Path(temporary.name), relative, corpus_id=corpus_id, auth_token=api_token, timeout=300.0)
                    result = ingest_document(api_base, document, auth_token=api_token, timeout=3600.0, poll_interval=2.0)
                    record["document_id"] = result["document_id"]
            previous_items[item_id] = record
            summary["uploaded"].append(relative)
        except Exception as exc:  # Per-item failure must not lose the delta checkpoint.
            summary["failed"].append({"path": relative, "error": f"{exc.__class__.__name__}: {exc}"})
    # Do not advance the checkpoint across an item failure. Graph will replay
    # that delta on the next run, while already-successful items are protected
    # by their ETag metadata. This makes interrupted runs safely resumable.
    if not summary["failed"]:
        state.update({"version": STATE_VERSION, "drive_id": drive_id, "root_item_id": root_item_id, "delta_link": delta_link})
    else:
        summary["checkpoint_advanced"] = False
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    env = os.environ.get
    parser.add_argument("--state-file", type=Path, default=Path(env("SHAREPOINT_STATE_FILE", ".sharepoint-delta.json")))
    parser.add_argument("--tenant-id", default=env("SHAREPOINT_TENANT_ID"))
    parser.add_argument("--client-id", default=env("SHAREPOINT_CLIENT_ID"))
    parser.add_argument("--site-hostname", default=env("SHAREPOINT_SITE_HOSTNAME"))
    parser.add_argument("--site-path", default=env("SHAREPOINT_SITE_PATH"))
    parser.add_argument("--folder-path", default=env("SHAREPOINT_FOLDER_PATH", ""))
    parser.add_argument("--api-base", default=env("MANUALS_RAG_API_BASE", "http://127.0.0.1:8600"))
    parser.add_argument("--api-token", default=env("MANUALS_RAG_AUTH_TOKEN"))
    parser.add_argument("--corpus-id", default=env("MANUALS_RAG_DEFAULT_CORPUS", "manuals_vendor_keyence"))
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    required = {"tenant_id": args.tenant_id, "client_id": args.client_id, "site_hostname": args.site_hostname, "site_path": args.site_path, "api_token": args.api_token, "client_secret": os.environ.get("SHAREPOINT_CLIENT_SECRET")}
    missing = [name for name, value in required.items() if not value]
    if missing:
        print(json.dumps({"error": "missing configuration", "fields": missing}, indent=2))
        return 2
    state = load_state(args.state_file)
    client = GraphClient(args.tenant_id, args.client_id, os.environ["SHAREPOINT_CLIENT_SECRET"])
    try:
        summary = sync_once(client, state, hostname=args.site_hostname, site_path=args.site_path, folder_path=args.folder_path, api_base=args.api_base, api_token=args.api_token, corpus_id=args.corpus_id, dry_run=args.dry_run, max_items=args.max_items)
        if not args.dry_run:
            save_state(args.state_file, state)
    except (OSError, ValueError, GraphError, RuntimeError) as exc:
        print(json.dumps({"error": f"{exc.__class__.__name__}: {exc}"}, indent=2))
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
