import base64
import io
import shutil
import time
from pathlib import Path

import pytest
from conftest import solid

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from openmoderate import Moderator  # noqa: E402
from openmoderate.server import fetch  # noqa: E402
from openmoderate.server.app import ServerSettings, create_app  # noqa: E402

RED, GREEN = (255, 0, 0), (0, 255, 0)


def png(color) -> bytes:
    buf = io.BytesIO()
    solid(color).save(buf, format="PNG")
    return buf.getvalue()


def client(fake_engine, **settings) -> TestClient:
    settings.setdefault("preload", False)
    app = create_app(Moderator(engine=fake_engine), ServerSettings(**settings))
    return TestClient(app)


def test_health_and_categories(fake_engine):
    c = client(fake_engine)
    assert c.get("/health").json()["status"] == "ok"
    names = [x["name"] for x in c.get("/v1/categories").json()["categories"]]
    assert "weapons" in names


def test_moderate_upload(fake_engine):
    c = client(fake_engine)
    r = c.post("/v1/moderate", files={"file": ("gun.png", png(RED), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["is_safe"] is False
    assert body["source"] == "gun.png"
    assert body["violations"][0]["name"] == "weapons"

    r2 = c.post("/v1/moderate/image", files={"file": ("gun.png", png(RED), "image/png")})
    assert r2.status_code == 200 and r2.json()["is_safe"] is False


def test_moderate_image_local(fake_engine, tmp_path):
    img = tmp_path / "safe.png"
    img.write_bytes(png(GREEN))
    c = client(fake_engine, allow_local_paths=False)
    assert c.post("/v1/moderate/image/local", json={"path": str(img)}).status_code == 403
    c2 = client(fake_engine, allow_local_paths=True)
    assert c2.post("/v1/moderate/image/local", json={"path": str(img)}).json()["is_safe"] is True
    assert c2.post("/v1/moderate/image/local", json={"path": r"C:\no-such-file.jpg"}).status_code == 404


def test_bad_and_empty_upload(fake_engine):
    c = client(fake_engine)
    assert c.post("/v1/moderate", files={"file": ("x.jpg", b"nope")}).status_code == 422
    assert c.post("/v1/moderate", files={"file": ("x.jpg", b"")}).status_code == 422
    assert c.post("/v1/moderate").status_code == 422


def test_upload_too_large(fake_engine):
    c = client(fake_engine, max_bytes=10)
    r = c.post("/v1/moderate", files={"file": ("big.png", png(RED))})
    assert r.status_code == 413


def test_batch_with_partial_failure(fake_engine):
    c = client(fake_engine)
    files = [
        ("files", ("a.png", png(RED))),
        ("files", ("b.png", png(GREEN))),
        ("files", ("c.jpg", b"broken")),
    ]
    results = c.post("/v1/moderate/batch", files=files).json()["results"]
    assert [r.get("is_safe") for r in results] == [False, True, None]
    assert "error" in results[2]


def test_batch_limit(fake_engine):
    c = client(fake_engine, max_batch=1)
    files = [("files", ("a.png", png(RED))), ("files", ("b.png", png(RED)))]
    assert c.post("/v1/moderate/batch", files=files).status_code == 413


def test_json_base64(fake_engine):
    c = client(fake_engine)
    r = c.post("/v1/moderate/json", json={"image_base64": base64.b64encode(png(RED)).decode()})
    assert r.json()["is_safe"] is False
    assert c.post("/v1/moderate/json", json={"image_base64": "!!!"}).status_code == 422
    assert c.post("/v1/moderate/json", json={}).status_code == 422


def test_urls_disabled_by_default(fake_engine):
    c = client(fake_engine)
    r = c.post("/v1/moderate/json", json={"url": "https://example.com/a.jpg"})
    assert r.status_code == 403


def test_url_fetch_when_enabled(fake_engine, monkeypatch):
    monkeypatch.setattr(
        "openmoderate.server.app.fetch_image_bytes", lambda url, max_bytes: png(RED)
    )
    c = client(fake_engine, allow_urls=True)
    r = c.post("/v1/moderate/json", json={"url": "https://example.com/a.jpg"})
    assert r.status_code == 200 and r.json()["is_safe"] is False


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/a.jpg",
        "http://localhost/a.jpg",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/a.jpg",
        "http://[::1]/a.jpg",
        "http://[::ffff:127.0.0.1]/a.jpg",
        "file:///etc/passwd",
        "ftp://example.com/a.jpg",
        "http://user:pw@example.com/a.jpg",
    ],
)
def test_ssrf_blocked(url):
    with pytest.raises(fetch.UnsafeURLError):
        fetch.validate_url(url)


def test_ssrf_blocked_through_api(fake_engine):
    c = client(fake_engine, allow_urls=True)
    r = c.post("/v1/moderate/json", json={"url": "http://169.254.169.254/latest/meta-data"})
    assert r.status_code == 422


def test_api_key(fake_engine):
    c = client(fake_engine, api_key="s3cret")
    assert c.get("/health").status_code == 200  # health stays open for load balancers
    assert c.get("/v1/categories").status_code == 401
    assert c.get("/v1/categories", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/v1/categories", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_preload_loads_model(fake_engine):
    app = create_app(Moderator(engine=fake_engine), ServerSettings(preload=True))
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is True
    assert fake_engine.text_calls == 1


def test_idle_unload_releases_model(fake_engine):
    app = create_app(
        Moderator(engine=fake_engine),
        ServerSettings(preload=False, idle_unload_seconds=0.5),
    )
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        c.post("/v1/moderate", files={"file": ("gun.png", png(RED), "image/png")})
        assert c.get("/health").json()["model_loaded"] is True
        time.sleep(1.2)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not c.get("/health").json()["model_loaded"]:
                break
            time.sleep(0.2)
        assert c.get("/health").json()["model_loaded"] is False
        assert fake_engine.unload_calls >= 1


def test_video_endpoint(tmp_path):
    pytest.importorskip("cv2")
    from conftest import RED_GUN, NearestColorEngine, make_video

    def video_client(**settings):
        settings.setdefault("preload", False)
        mod = Moderator(engine=NearestColorEngine(RED_GUN))
        return TestClient(create_app(mod, ServerSettings(**settings)))

    data = make_video(tmp_path / "v.mp4", [(GREEN, 1), (RED, 2), (GREEN, 1)]).read_bytes()
    c = video_client()
    r = c.post("/v1/moderate/video?min_frames=1", files={"file": ("clip.mp4", data)})
    assert r.status_code == 200
    body = r.json()
    assert body["is_safe"] is False and body["source"] == "clip.mp4"
    assert body["segments"][0]["name"] == "weapons"

    r = c.post("/v1/moderate/video?fps=2&stop_on_violation=true", files={"file": ("c.mp4", data)})
    assert r.json()["stopped_early"] is True

    assert c.post("/v1/moderate/video?fps=50", files={"file": ("c.mp4", data)}).status_code == 422
    r_sparse = c.post(
        "/v1/moderate/video?sample_interval=5&min_frames=1",
        files={"file": ("c.mp4", data)},
    )
    assert r_sparse.status_code == 200
    assert r_sparse.json()["sample_interval_seconds"] == 5.0
    bad = c.post("/v1/moderate/video", files={"file": ("x.mp4", b"nope")})
    assert bad.status_code == 422

    short = video_client(max_video_seconds=2)
    assert short.post("/v1/moderate/video", files={"file": ("c.mp4", data)}).status_code == 413
    small = video_client(max_video_bytes=100)
    assert small.post("/v1/moderate/video", files={"file": ("c.mp4", data)}).status_code == 413


def test_youtube_url_validation():
    from openmoderate.server.youtube import YouTubeURLError, validate_youtube_url

    ok = validate_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert ok.startswith("https://")
    validate_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    with pytest.raises(YouTubeURLError):
        validate_youtube_url("https://example.com/watch?v=dQw4w9WgXcQ")
    with pytest.raises(YouTubeURLError):
        validate_youtube_url("http://127.0.0.1/watch?v=1")


def test_youtube_browser_cookie_fallback(monkeypatch, tmp_path):
    pytest.importorskip("yt_dlp")
    from yt_dlp.utils import DownloadError

    import openmoderate.server.youtube as ytmod

    video = tmp_path / "video.mp4"
    video.write_bytes(b"\x00\x00\x00\x20ftypmp42")

    uses_browser: list[bool] = []

    def fake_extract(url, ydl_opts, tmpdir, max_bytes):
        uses_browser.append("cookiesfrombrowser" in ydl_opts)
        if "cookiesfrombrowser" in ydl_opts:
            raise DownloadError("ERROR: Could not copy Chrome cookie database")
        shutil.copy(video, Path(tmpdir) / "video.mp4")
        return str(Path(tmpdir) / "video.mp4"), f"clip ({url})"

    monkeypatch.setenv("OPENMODERATE_YTDLP_COOKIES_FROM_BROWSER", "chrome")
    monkeypatch.delenv("OPENMODERATE_YTDLP_COOKIES_FILE", raising=False)
    monkeypatch.setattr(ytmod, "_extract_youtube_file", fake_extract)

    path, source, tmpdir = ytmod.download_youtube_video(
        "https://youtu.be/x", max_bytes=1_000_000
    )
    assert uses_browser == [True, False]
    assert Path(path).is_file()
    shutil.rmtree(tmpdir, ignore_errors=True)


def test_youtube_endpoint(tmp_path, fake_engine, monkeypatch):
    pytest.importorskip("cv2")
    from conftest import RED_GUN, NearestColorEngine, make_video

    data = make_video(tmp_path / "v.mp4", [(GREEN, 1), (RED, 2), (GREEN, 1)]).read_bytes()
    video_path = tmp_path / "downloaded.mp4"
    video_path.write_bytes(data)

    def fake_download(url, *, max_bytes):
        return str(video_path), f"clip ({url})", str(tmp_path)

    monkeypatch.setattr("openmoderate.server.youtube.download_youtube_video", fake_download)
    mod = Moderator(engine=NearestColorEngine(RED_GUN))
    app = create_app(mod, ServerSettings(preload=False, allow_youtube=True))
    c = TestClient(app)
    r = c.post(
        "/v1/moderate/video/youtube"
        "?url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3Dtest"
        "&min_frames=1"
    )
    assert r.status_code == 200
    body = r.json()
    assert body["is_safe"] is False
    assert "youtube.com" in body["source"]

    off = TestClient(
        create_app(mod, ServerSettings(preload=False, allow_youtube=False))
    )
    assert (
        off.post("/v1/moderate/video/youtube?url=https%3A%2F%2Fyoutu.be%2Fx").status_code
        == 403
    )
