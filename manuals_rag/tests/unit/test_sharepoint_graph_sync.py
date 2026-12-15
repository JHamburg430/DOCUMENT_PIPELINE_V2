from __future__ import annotations

from pathlib import Path

from scripts.ingest import sharepoint_graph_sync as sync


class FakeGraph:
    def __init__(self, pages: list[dict]):
        self.pages = pages
        self.calls: list[str] = []

    def json(self, path: str) -> dict:
        self.calls.append(path)
        if path.startswith("/sites/") and path.endswith("/drive"):
            return {"id": "drive-1"}
        if path.startswith("/sites/"):
            return {"id": "site-1"}
        if path.endswith("/root:/Manuals"):
            return {"id": "folder-1"}
        if path.endswith("/delta"):
            return self.pages.pop(0)
        if path.startswith("https://delta.example/"):
            return self.pages.pop(0)
        raise AssertionError(f"unexpected Graph path: {path}")


def _item(item_id: str, name: str, *, etag: str = "1", deleted: bool = False) -> dict:
    value = {"id": item_id, "name": name, "eTag": etag, "size": 3, "lastModifiedDateTime": "2026-10-02T00:00:00Z", "parentReference": {"path": "/drives/drive-1/root:/Manuals"}, "webUrl": f"https://sharepoint/{name}"}
    if deleted:
        value["deleted"] = {}
    return value


def test_delta_sync_uploads_changed_pdfs_and_skips_non_pdfs(monkeypatch, tmp_path: Path):
    graph = FakeGraph([{"value": [_item("pdf-1", "guide.pdf"), _item("doc-1", "notes.docx")], "@odata.deltaLink": "https://delta.example/1"}])
    uploaded: list[str] = []

    def fake_upload(api_base, path, relative_path, **kwargs):
        uploaded.append(relative_path)
        assert path.read_bytes() == b"pdf"
        return {"document_id": "doc-local-1"}

    monkeypatch.setattr(sync, "upload_document", fake_upload)
    monkeypatch.setattr(sync, "ingest_document", lambda *args, **kwargs: {"document_id": "doc-local-1", "run_id": "run-1", "status": "completed"})
    state = sync._state_default()
    result = sync.sync_once(graph, state, hostname="tenant.sharepoint.com", site_path="sites/Team", folder_path="Manuals", api_base="http://api", api_token="api-token", corpus_id="manuals", downloader=lambda _: b"pdf")

    assert result["uploaded"] == ["guide.pdf"]
    assert result["skipped_non_pdf"] == ["notes.docx"]
    assert uploaded == ["guide.pdf"]
    assert state["delta_link"] == "https://delta.example/1"


def test_delta_sync_replays_failed_checkpoint_and_does_not_advance(monkeypatch):
    graph = FakeGraph([{"value": [_item("pdf-1", "guide.pdf")], "@odata.deltaLink": "https://delta.example/2"}])
    monkeypatch.setattr(sync, "upload_document", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("API unavailable")))
    state = sync._state_default()
    result = sync.sync_once(graph, state, hostname="tenant.sharepoint.com", site_path="sites/Team", folder_path="Manuals", api_base="http://api", api_token="api-token", corpus_id="manuals", downloader=lambda _: b"pdf")

    assert result["failed"][0]["path"] == "guide.pdf"
    assert state["delta_link"] is None
    assert result["checkpoint_advanced"] is False


def test_delta_sync_reconciles_deleted_item():
    graph = FakeGraph([{"value": [_item("pdf-1", "guide.pdf", deleted=True)], "@odata.deltaLink": "https://delta.example/3"}])
    state = sync._state_default()
    state["items"]["pdf-1"] = {"relative_path": "guide.pdf", "eTag": "1"}
    result = sync.sync_once(graph, state, hostname="tenant.sharepoint.com", site_path="sites/Team", folder_path="Manuals", api_base="http://api", api_token="api-token", corpus_id="manuals")

    assert result["deleted"] == ["pdf-1"]
    assert "pdf-1" not in state["items"]


def test_download_item_prefers_authenticated_content_and_falls_back(monkeypatch):
    calls: list[str] = []

    class Client:
        def bytes(self, url: str) -> bytes:
            calls.append(url)
            if url.endswith("/content"):
                raise sync.GraphError(502, "bad gateway")
            return b"pdf"

    item = {"@microsoft.graph.downloadUrl": "https://download.example/item.pdf"}
    assert sync._download_item(Client(), "drive-1", "pdf-1", item) == b"pdf"
    assert calls == [
        "https://graph.microsoft.com/v1.0/drives/drive-1/items/pdf-1/content",
        "https://download.example/item.pdf",
    ]
