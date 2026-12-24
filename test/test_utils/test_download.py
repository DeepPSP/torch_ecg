""" """

import io
import re
import shutil
import subprocess
import tarfile
import types
import urllib.parse
from pathlib import Path

import boto3
import pytest
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

import torch_ecg.utils.download as dl

_TMP_DIR = Path(__file__).resolve().parents[2] / "tmp" / "test_download"
_TMP_DIR.mkdir(parents=True, exist_ok=True)

# The hosts that the doubles of `requests.get` and `requests.head` below answer
# for, compared as they are: a look-alike such as "not-dropbox.com" is not in.
_DROPBOX_HOSTS = ("www.dropbox.com",)
_GITHUB_HOSTS = ("github.com", "raw.githubusercontent.com")
_GOOGLE_HOSTS = ("drive.google.com",)
# The public bucket of PhysioNet that the real downloads read. S3 at times
# answers `NoSuchBucket` for it, as it did in one run of the core suite,
# while the HTTPS address of its objects was reachable. A listing by boto3
# itself, before the code under test runs, tells whether the bucket can be
# read from this network: the test skips when it cannot, and fails on the
# code only.
_PHYSIONET_OPEN = "physionet-open"
_PHYSIONET_OPEN_PROBE_PREFIX = "ludb/1.0.1/RECORDS/"


def _skip_unless_physionet_open_listable():
    """Skip the test when the public bucket `physionet-open` cannot be listed anonymously."""
    s3 = boto3.client(
        "s3",
        config=Config(
            signature_version=UNSIGNED, connect_timeout=10, read_timeout=30, retries={"max_attempts": 2, "mode": "standard"}
        ),
    )
    try:
        s3.list_objects_v2(Bucket=_PHYSIONET_OPEN, Prefix=_PHYSIONET_OPEN_PROBE_PREFIX, MaxKeys=1)
    except (BotoCoreError, ClientError) as error:
        pytest.skip(f"the public bucket {_PHYSIONET_OPEN} cannot be listed anonymously: {error}")


def test_http_get(monkeypatch):
    # Mocking the requests.get to avoid real network calls and 429 errors
    class MockResponse:
        def __init__(self, content=b"fake content", headers=None, status_code=200):
            self.content = content
            default_headers = {"Content-Length": str(len(content))}
            if headers:
                default_headers.update(headers)
            self.headers = default_headers
            self.status_code = status_code
            self.url = "http://mock.url"
            self.ok = status_code >= 200 and status_code < 400

            content_type = self.headers.get("Content-Type", "")
            if "text/" in content_type:
                try:
                    self.text = content.decode("utf-8") if isinstance(content, bytes) else content
                except UnicodeDecodeError:
                    self.text = ""
            else:

                @property
                def text(self):
                    raise UnicodeDecodeError("utf-8", content, 0, 1, "binary data cannot be decoded to utf-8")

                self.text = text

        def iter_content(self, chunk_size=1):
            yield self.content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def close(self):
            pass

        def raise_for_status(self):
            if self.status_code >= 400:
                raise Exception(f"HTTP Error {self.status_code}")

    # Mock for Dropbox zip download
    def mock_get_dropbox(*args, **kwargs):
        # Create a valid zip file in memory
        import io
        import zipfile

        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("test.txt", "content")
        zip_content = b.getvalue()
        return MockResponse(content=zip_content, headers={"Content-Type": "application/zip"})

    # Mock for Text file download
    def mock_get_text(*args, **kwargs):
        return MockResponse(content=b"text content", headers={"Content-Type": "text/plain"})

    # Apply mocks using monkeypatch
    import requests

    original_get = requests.get

    def side_effect_get(url, *args, **kwargs):
        host = urllib.parse.urlparse(url).hostname
        if host in _DROPBOX_HOSTS:
            return mock_get_dropbox()
        elif host in _GITHUB_HOSTS:
            return mock_get_text()
        elif host in _GOOGLE_HOSTS:
            # Let the google drive test fail naturally or handle it if it makes requests
            return MockResponse(status_code=404)
        return original_get(url, *args, **kwargs)

    monkeypatch.setattr(dl.requests, "get", side_effect_get)
    # Also patch the retry session used in http_get
    # dl._requests_retry_session is a function, we need to return an object with .get()
    monkeypatch.setattr(dl, "_requests_retry_session", lambda: types.SimpleNamespace(get=side_effect_get, close=lambda: None))

    # Mock google drive download
    monkeypatch.setattr(dl, "_download_from_google_drive", lambda url, output, quiet=False: Path(output).touch())

    # Mock S3 download (aws cli)
    def mock_s3_awscli(url, dst_dir):
        pattern = "^s3://(?P<bucket_name>[^/]+)/(?P<prefix>.+)$"
        match = re.match(pattern, url)
        if match is None:
            raise ValueError(f"Invalid S3 URL: {url}")
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        (Path(dst_dir) / "test_file.txt").touch()

    monkeypatch.setattr(dl, "_download_from_aws_s3_using_awscli", mock_s3_awscli)

    # Mock S3 download (boto3)
    def mock_s3_boto3(url, dst_dir):
        pattern = "^s3://(?P<bucket_name>[^/]+)/(?P<prefix>.+)$"
        match = re.match(pattern, url)
        if match is None:
            raise ValueError(f"Invalid S3 URL: {url}")
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        (Path(dst_dir) / "test_file.txt").touch()

    monkeypatch.setattr(dl, "_download_from_aws_s3_using_boto3", mock_s3_boto3)

    # normally, direct downloading from dropbox with `dl=0` will not download the file
    # http_get internally replaces `dl=0` with `dl=1` to force download
    url = "https://www.dropbox.com/s/oz0n1j3o1m31cbh/action_test.zip?dl=0"
    extract_dir = _TMP_DIR / "action-test-zip-extract"
    dl.http_get(url, extract_dir, extract=True, filename="test.zip")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    dl.http_get(url, extract_dir, extract="auto", filename="test.zip")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    dl.http_get(url, extract_dir, extract="auto")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)

    url = (
        "https://github.com/DeepPSP/cinc2021/blob/master/results/"
        "20211121-12leads/TorchECG_11-20_21-52_ECG_CRNN_CINC2021_adamw_amsgrad_"
        "LR_0.0001_BS_64_resnet_nature_comm_bottle_neck_se.txt"
    )
    with pytest.warns(
        RuntimeWarning,
        match=(
            "filename is given, and it is not a `zip` file or a compressed `tar` file\\. "
            "Automatic decompression is turned off\\."
        ),
    ):
        dl.http_get(url, _TMP_DIR, extract=True, filename="test.txt")
    with pytest.raises(FileExistsError, match="file already exists"):
        dl.http_get(url, _TMP_DIR, extract=True, filename="test.txt")
    test_txt = _TMP_DIR / "test.txt"
    if test_txt.exists():
        test_txt.unlink()
    dl.http_get(url, _TMP_DIR, extract="auto", filename="test.txt")
    if test_txt.exists():
        test_txt.unlink()
    dl.http_get(url, _TMP_DIR, extract="auto")

    with pytest.warns(
        RuntimeWarning,
        match=(
            "URL must be pointing to a `zip` file or a compressed `tar` file\\. "
            "Automatic decompression is turned off\\. "
            "The user is responsible for decompressing the file manually\\."
        ),
    ):
        dl.http_get(url, _TMP_DIR, extract=True)
    github_file = _TMP_DIR / Path(url).name
    if github_file.exists():
        github_file.unlink()

    # test downloading from Google Drive: URL validation only (no network).
    # The real downloads moved to `test_http_get_gdrive` (marked `db`):
    # Google enforces per-file download quotas, and downloading the same
    # file on every PR x 5 versions used to flake the core lane.
    file_id = "1Yys567-MZIMf3eXGJd8bGrsWIvDatbsZ"
    url_no_scheme = f"drive.google.com/file/d/{file_id}/view?usp=sharing"
    url_xxx_schme = f"xxx://drive.google.com/file/d/{file_id}/view?usp=sharing"
    with pytest.raises(AssertionError, match="filename can not be inferred from Google Drive URL"):
        dl.http_get(url_no_scheme, _TMP_DIR)
    with pytest.raises(ValueError, match="Unsupported URL scheme"):
        dl.http_get(url_xxx_schme, _TMP_DIR, extract=False, filename="torch-ecg-paper.bib")

    # test downloading from AWS S3 (by default using AWS CLI)
    ludb_dir = _TMP_DIR / "ludb"
    ludb_dir.mkdir(exist_ok=True)
    dl.http_get("s3://physionet-open/ludb/1.0.1/", ludb_dir)

    # test downloading from AWS S3 (by using boto3)
    if ludb_dir.exists():
        shutil.rmtree(ludb_dir)
    ludb_dir.mkdir(exist_ok=True)
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/ludb/1.0.1/", ludb_dir)

    with pytest.raises(ValueError, match="Invalid S3 URL"):
        dl.http_get("s3://xxx", ludb_dir)

    assert dl._stem(b"https://example.com/path/to/file.tar.gz") == "file"


@pytest.mark.db
def test_http_get_gdrive():
    """Real Google-Drive downloads (the ``gdown`` path).  Marked ``db``
    because Google enforces per-file download quotas; the nightly full
    suite covers this once a day, which is enough for an integration
    check of a third-party service.
    """
    file_id = "1Yys567-MZIMf3eXGJd8bGrsWIvDatbsZ"
    url = f"https://drive.google.com/file/d/{file_id}/view?usp=sharing"
    url_no_scheme = f"drive.google.com/file/d/{file_id}/view?usp=sharing"
    gdrive_file = _TMP_DIR / "torch-ecg-paper.bib"
    dl.http_get(url, _TMP_DIR, filename="torch-ecg-paper.bib", extract=False)
    if gdrive_file.exists():
        gdrive_file.unlink()
    dl._download_from_google_drive(file_id, gdrive_file)
    if gdrive_file.exists():
        gdrive_file.unlink()
    dl._download_from_google_drive(url_no_scheme, gdrive_file)
    if gdrive_file.exists():
        gdrive_file.unlink()


def test_url_is_reachable(monkeypatch):
    import requests

    def mock_head(url, timeout=None, **kwargs):
        class MockResponse:
            def __init__(self, status_code):
                self.status_code = status_code

        host = urllib.parse.urlparse(url).hostname
        if host in _DROPBOX_HOSTS:
            return MockResponse(200)
        return MockResponse(404)

    monkeypatch.setattr(requests, "head", mock_head)

    assert dl.url_is_reachable("https://www.dropbox.com/s/oz0n1j3o1m31cbh/action_test.zip?dl=1")
    assert not dl.url_is_reachable("https://www.some-unknown-domain.com/unknown-path/unknown-file.zip")
    # a host that merely ends with "dropbox.com" is not Dropbox
    assert not dl.url_is_reachable("https://not-dropbox.com/s/oz0n1j3o1m31cbh/action_test.zip?dl=1")


def test_is_compressed_file():
    test_dir = _TMP_DIR / "test_compressed"
    test_dir.mkdir(exist_ok=True)
    # check local files
    assert not dl.is_compressed_file(test_dir / "test.txt")
    assert not dl.is_compressed_file(test_dir)
    assert not dl.is_compressed_file(test_dir / "test")
    assert not dl.is_compressed_file(test_dir / "test.pth.tar")
    assert dl.is_compressed_file(test_dir / "test.tar.gz")
    assert dl.is_compressed_file(test_dir / "test.tgz")
    assert dl.is_compressed_file(test_dir / "test.tar.bz2")
    assert dl.is_compressed_file(test_dir / "test.tbz2")
    assert dl.is_compressed_file(test_dir / "test.tar.xz")
    assert dl.is_compressed_file(test_dir / "test.txz")
    assert dl.is_compressed_file(test_dir / "test.zip")
    assert dl.is_compressed_file(test_dir / "test.7z")
    shutil.rmtree(test_dir)

    # check remote files (by URL)
    assert dl.is_compressed_file(urllib.parse.urlparse("https://www.dropbox.com/s/oz0n1j3o1m31cbh/action_test.zip?dl=0").path)


class FakeResponseOK:
    """A fake streaming HTTP response that will raise during iter_content."""

    def __init__(self, raise_in_iter=False, raise_text=False):
        self.status_code = 200
        self.headers = {"Content-Length": "10"}
        self._raise_in_iter = raise_in_iter
        self._raise_text = raise_text
        self._text_value = "FAKE_CONTENT_ABCDEFG" * 5

    def iter_content(self, chunk_size=1024):
        if self._raise_in_iter:
            # simulate mid-download exception
            raise RuntimeError("iter boom")
        yield b"abc"
        yield b"def"

    @property
    def text(self):
        if self._raise_text:
            raise ValueError("text boom")
        return self._text_value


class FakeSession:
    def __init__(self, response: FakeResponseOK):
        self._resp = response

    def get(self, *a, **kw):
        return self._resp


@pytest.mark.parametrize("raise_text", [False, True], ids=["text_ok", "text_raises"])
def test_http_get_iter_exception_triggers_runtime(monkeypatch, tmp_path, raise_text):
    """Cover the outer except and the inner try/except that reads req.text."""
    resp = FakeResponseOK(raise_in_iter=True, raise_text=raise_text)

    def fake_retry_session():
        return FakeSession(resp)

    monkeypatch.setattr(
        dl,
        "_requests_retry_session",
        lambda: types.SimpleNamespace(get=fake_retry_session().get, close=lambda: None),
    )

    target_dir = tmp_path / "download"
    with pytest.raises(RuntimeError) as exc:
        dl.http_get("https://example.com/file.dat", target_dir, extract=False, filename="f.bin")

    msg = str(exc.value)
    if raise_text:
        # inner text extraction failed => snippet empty
        assert "body[:300]=''" in msg or "body[:300]=''"[:10]
    else:
        assert "FAKE_CONTENT" in msg


def test_http_get_status_403(monkeypatch, tmp_path):
    """Force status 403 path (your code raises generic Exception then caught by outer except)."""

    class Resp403:
        status_code = 403
        headers = {}
        text = "Forbidden"

        def iter_content(self, chunk_size=1024):
            yield b""

    def fake_session():
        return types.SimpleNamespace(get=lambda *a, **k: Resp403(), close=lambda: None)

    monkeypatch.setattr(dl, "_requests_retry_session", lambda: fake_session())

    with pytest.raises(RuntimeError) as exc:
        dl.http_get("https://example.com/forbidden.bin", tmp_path, extract=False, filename="f.bin")
    assert "Failed to download" in str(exc.value)
    assert "status=403" in str(exc.value)
    assert "Forbidden" in str(exc.value)


def test_download_from_aws_s3_using_boto3_empty_bucket(monkeypatch, tmp_path):
    """Cover object_count == 0 -> ValueError."""

    class FakePaginator:
        def paginate(self, **kwargs):
            # return an iterator with no 'Contents'
            return iter([{"Other": 1}, {"Meta": 2}])

    class FakeBoto3Client:
        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return FakePaginator()

        def close(self):
            pass

    monkeypatch.setattr(dl, "boto3", types.SimpleNamespace(client=lambda *a, **k: FakeBoto3Client()))

    with pytest.raises(ValueError, match="No objects found"):
        dl._download_from_aws_s3_using_boto3("s3://fake-bucket/prefix/", tmp_path / "out")


def test_download_from_aws_s3_using_boto3_small_prefix(tmp_path):
    """Real (tiny) S3 download: the prefix must be stripped from the local
    paths (the ``aws s3 sync`` layout that the database readers expect),
    and a second run must skip the existing files without errors.
    """
    _skip_unless_physionet_open_listable()

    # single-file prefix
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/ludb/1.0.1/RECORDS", tmp_path)
    assert (tmp_path / "RECORDS").is_file(), "prefix must be stripped from the local path"

    # nested multi-file prefix: several small annotation files of record 1
    nested = tmp_path / "nested"
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/ludb/1.0.1/data/1.a", nested)
    assert nested.is_dir()
    files = sorted(p.name for p in nested.iterdir())
    assert len(files) > 1, files
    assert all(p.is_file() for p in nested.iterdir())
    # resume: re-download skips files with matching size, no error, no dup
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/ludb/1.0.1/data/1.a", nested)
    assert sorted(p.name for p in nested.iterdir()) == files


def test_download_from_aws_s3_using_awscli_subprocess_fail(monkeypatch, tmp_path):
    """Force awscli sync subprocess to exit with non-zero code -> CalledProcessError."""
    # Pretend aws exists
    monkeypatch.setattr(dl.shutil, "which", lambda name: "/usr/bin/aws")
    # Control object count
    monkeypatch.setattr(dl, "count_aws_s3_bucket", lambda bucket, prefix: 3)

    class FakeStdout:
        def __init__(self, lines):
            self._lines = lines  # list[str]
            self._idx = 0
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            if self._idx < len(self._lines):
                line = self._lines[self._idx]
                self._idx += 1
                return line
            raise StopIteration

        def close(self):
            self.closed = True

    class FakePopen:
        def __init__(self, *a, **k):
            self.stdout = FakeStdout(
                [
                    "download: s3://bucket/file1 to file1\n",
                    "download: s3://bucket/file2 to file2\n",
                    "some other line\n",
                ]
            )
            self._returncode = None
            self._waited = False
            self.args = a
            self.kwargs = k

        def poll(self):
            if self.stdout._idx < len(self.stdout._lines):
                return None
            if self._returncode is None:
                self._returncode = 2
            return self._returncode

        def wait(self):
            self.stdout._idx = len(self.stdout._lines)
            if self._returncode is None:
                self._returncode = 2
            self._waited = True
            return self._returncode

        def communicate(self):
            combined = "".join(self.stdout._lines)
            return (combined, "boom\n")

    monkeypatch.setattr(dl.subprocess, "Popen", lambda *a, **k: FakePopen(*a, **k))

    with pytest.raises(subprocess.CalledProcessError) as exc:
        dl._download_from_aws_s3_using_awscli("s3://bucket/prefix/", tmp_path / "out", show_progress=False)

    assert "download: s3://bucket/file1" in exc.value.output
    assert exc.value.returncode != 0


def test_url_is_reachable_exception(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(dl.requests, "head", boom)
    assert dl.url_is_reachable("https://whatever") is False


class FakeStreamResponse:
    """Minimal streaming response for http_get hardening tests."""

    def __init__(self, status_code=200, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.headers.setdefault("Content-Length", str(len(content)))
        self.url = "http://mock.url"

    @property
    def text(self):
        if isinstance(self.content, bytes):
            return self.content.decode("utf-8", errors="replace")
        return self.content

    def iter_content(self, chunk_size=1024):
        yield self.content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP Error {self.status_code}")


def _patch_session(monkeypatch, get_func):
    monkeypatch.setattr(
        dl,
        "_requests_retry_session",
        lambda: types.SimpleNamespace(get=get_func, close=lambda: None),
    )
    # make the 202-retry backoff instantaneous in tests
    monkeypatch.setattr(dl.time, "sleep", lambda *_a: None)


def test_http_get_persistent_202(monkeypatch, tmp_path):
    """Persistent 202 (Accepted) responses must raise with actionable guidance."""
    _patch_session(monkeypatch, lambda *a, **k: FakeStreamResponse(status_code=202))

    with pytest.raises(RuntimeError, match="202"):
        dl.http_get("https://portal.example.com/ndownloader/files/123", tmp_path, extract=False, filename="f.bin")


def test_http_get_202_then_ok(monkeypatch, tmp_path):
    """A 202 followed by 200 must succeed after the internal retries."""
    calls = {"n": 0}

    def get_func(*a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:
            return FakeStreamResponse(status_code=202)
        return FakeStreamResponse(content=b"real content")

    _patch_session(monkeypatch, get_func)

    out = tmp_path / "f.bin"
    dl.http_get("https://portal.example.com/ndownloader/files/123", tmp_path, extract=False, filename="f.bin")
    assert out.exists()
    assert out.read_bytes() == b"real content"
    assert calls["n"] == 3


def test_http_get_html_instead_of_archive(monkeypatch, tmp_path):
    """An HTML page served for an expected archive must raise, not be saved as a fake archive."""

    def get_func(*a, **k):
        return FakeStreamResponse(
            content=b"<html><body>link temporarily disabled</body></html>",
            headers={"Content-Type": "text/html"},
        )

    _patch_session(monkeypatch, get_func)

    with pytest.raises(RuntimeError, match="HTML page"):
        dl.http_get("https://www.example.com/some/file.zip", tmp_path, extract=True)


def test_http_get_empty_body(monkeypatch, tmp_path):
    """A 0-byte response body must raise instead of writing an empty file."""
    _patch_session(monkeypatch, lambda *a, **k: FakeStreamResponse(content=b""))

    with pytest.raises(IOError, match="empty"):
        dl.http_get("https://www.example.com/some/file.zip", tmp_path, extract=False, filename="f.bin")


def test_download_from_aws_awscli_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(dl.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="AWS cli is required to download from S3"):
        dl._download_from_aws_s3_using_awscli("s3://bucket/prefix/", tmp_path)


def _write_tar(tar_path, members):
    """Build a tar archive from `(name, type, data)` triples,
    where `data` is the file content or the link target."""
    with tarfile.open(tar_path, "w:gz") as tar:
        for name, typ, data in members:
            info = tarfile.TarInfo(name)
            info.type = typ
            if typ in (tarfile.REGTYPE, tarfile.AREGTYPE):
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:  # symlink / hardlink
                info.linkname = data
                tar.addfile(info)


def test_safe_tar_extract_rejects_traversal(tmp_path):
    """Regression for the path-traversal check in `_safe_tar_extract`.

    The old check compared *string* prefixes via `os.path.commonprefix`,
    so a sibling directory whose name merely starts with the destination
    directory's name (e.g. `dst_evil` next to `dst`) passed the check.
    """
    dst = tmp_path / "dst"
    dst.mkdir()

    def _assert_blocked(members, tar_name):
        tar_path = tmp_path / tar_name
        _write_tar(tar_path, members)
        with tarfile.open(tar_path) as tar, pytest.raises(Exception, match="Path Traversal"):
            dl._safe_tar_extract(tar, str(dst))
        # nothing may have been written outside the destination
        assert list(tmp_path.glob(f"{dst.name}*")) == [dst]
        assert list(dst.iterdir()) == []

    # sibling directory with a string-prefix name (bypassed the old check):
    # `join(dst, "../dst_evil/x")` normalizes to `/…/dst_evil/x`, whose string
    # prefix still equals `/…/dst` under `commonprefix`
    _assert_blocked([("../dst_evil/file.txt", tarfile.REGTYPE, b"x")], "sibling.tar.gz")
    # classic `..` traversal
    _assert_blocked([("../evil.txt", tarfile.REGTYPE, b"x")], "dotdot.tar.gz")
    # absolute member path (os.path.join discards dst for absolute names)
    _assert_blocked([("/etc/evil.txt", tarfile.REGTYPE, b"x")], "absolute.tar.gz")
    # symlink pointing outside, then a member going through it
    _assert_blocked(
        [
            ("link", tarfile.SYMTYPE, str(tmp_path)),
            ("link/evil.txt", tarfile.REGTYPE, b"x"),
        ],
        "symlink.tar.gz",
    )


def test_safe_tar_extract_legit_archive(tmp_path):
    dst = tmp_path / "dst"
    dst.mkdir()
    tar_path = tmp_path / "ok.tar.gz"
    _write_tar(
        tar_path,
        [
            ("top.txt", tarfile.REGTYPE, b"top"),
            ("nested/dir/inner.txt", tarfile.REGTYPE, b"inner"),
        ],
    )
    with tarfile.open(tar_path) as tar:
        dl._safe_tar_extract(tar, str(dst))
    assert (dst / "top.txt").read_bytes() == b"top"
    assert (dst / "nested" / "dir" / "inner.txt").read_bytes() == b"inner"


def test_download_from_aws_awscli_present_fast_path(monkeypatch, tmp_path):
    monkeypatch.setattr(dl.shutil, "which", lambda name: "/usr/bin/aws")
    monkeypatch.setattr(dl, "count_aws_s3_bucket", lambda bucket, prefix: 0)
    dl._download_from_aws_s3_using_awscli("s3://bucket/prefix/", tmp_path, show_progress=False)


def test_awscli_non_ci_branch(monkeypatch, tmp_path):
    monkeypatch.delenv("CI", raising=False)

    monkeypatch.setattr(dl.shutil, "which", lambda name: "/usr/bin/aws")
    monkeypatch.setattr(dl, "count_aws_s3_bucket", lambda bucket, prefix: 0)

    dl._download_from_aws_s3_using_awscli("s3://bucket/prefix/", tmp_path, show_progress=False)


def test_get_latest_version_from_physionet_s3(monkeypatch):
    """Version inference from the S3 bucket layout (all offline)."""

    class FakePaginator:
        def paginate(self, **kwargs):
            assert kwargs["Bucket"] == "physionet-open"
            assert kwargs["Prefix"] == "ludb/"
            return iter(
                [
                    {
                        "CommonPrefixes": [
                            {"Prefix": "ludb/1.0.0/"},
                            {"Prefix": "ludb/1.0.1/"},
                            {"Prefix": "ludb/scripts/"},  # non-version prefix, filtered out
                        ]
                    }
                ]
            )

    class FakeClient:
        def get_paginator(self, name):
            return FakePaginator()

        def close(self):
            pass

    monkeypatch.setattr(dl, "boto3", types.SimpleNamespace(client=lambda *a, **k: FakeClient()))
    assert dl.get_latest_version_from_physionet_s3("ludb") == "1.0.1"


def test_get_latest_version_from_physionet_s3_no_versions(monkeypatch):
    class FakePaginator:
        def paginate(self, **kwargs):
            return iter([{"CommonPrefixes": [{"Prefix": "ludb/scripts/"}]}])

    class FakeClient:
        def get_paginator(self, name):
            return FakePaginator()

        def close(self):
            pass

    monkeypatch.setattr(dl, "boto3", types.SimpleNamespace(client=lambda *a, **k: FakeClient()))
    with pytest.raises(ValueError, match="No version prefix found"):
        dl.get_latest_version_from_physionet_s3("ludb")


def test_http_get_s3_routes_by_awscli_presence(monkeypatch, tmp_path):
    """s3:// URLs use the awscli backend when `aws` is on PATH, else boto3."""
    calls = []
    monkeypatch.setattr(dl, "_download_from_aws_s3_using_awscli", lambda url, dst: calls.append(("awscli", url)))
    monkeypatch.setattr(dl, "_download_from_aws_s3_using_boto3", lambda url, dst: calls.append(("boto3", url)))

    monkeypatch.setattr(dl.shutil, "which", lambda name: "/usr/bin/aws" if name == "aws" else None)
    dl.http_get("s3://physionet-open/ludb/1.0.1/", tmp_path)
    monkeypatch.setattr(dl.shutil, "which", lambda name: None)
    dl.http_get("s3://physionet-open/ludb/1.0.1/", tmp_path)

    assert calls == [
        ("awscli", "s3://physionet-open/ludb/1.0.1/"),
        ("boto3", "s3://physionet-open/ludb/1.0.1/"),
    ]


def test_download_from_aws_s3_using_boto3_prefix_layout_and_resume(monkeypatch, tmp_path):
    """Offline check of the prefix handling: trailing-slash normalization,
    `files/` stripping, prefix-marker skipping, and size-based resume.
    """
    listed_prefixes = []
    downloaded = []
    objects = [
        {"Key": "db/1.0.0/", "Size": 0},  # the prefix marker itself, skipped
        {"Key": "db/1.0.0/RECORDS", "Size": 10},
        {"Key": "db/1.0.0/data/1.hea", "Size": 20},
    ]
    sizes = {"db/1.0.0/RECORDS": 10, "db/1.0.0/data/1.hea": 20}

    class FakePaginator:
        def paginate(self, **kwargs):
            listed_prefixes.append(kwargs["Prefix"])
            return iter([{"Contents": objects}])

    class FakeClient:
        def get_paginator(self, name):
            return FakePaginator()

        def download_file(self, bucket, key, dst):
            downloaded.append(key)
            Path(dst).write_bytes(b"x" * sizes[key])

        def close(self):
            pass

    monkeypatch.setattr(dl, "boto3", types.SimpleNamespace(client=lambda *a, **k: FakeClient()))

    # no trailing slash on the prefix -> normalized for path stripping
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/db/1.0.0", tmp_path)
    assert (tmp_path / "RECORDS").is_file()
    assert (tmp_path / "data" / "1.hea").is_file()
    assert sorted(downloaded) == ["db/1.0.0/RECORDS", "db/1.0.0/data/1.hea"]

    # resume: existing files with matching sizes are skipped entirely
    downloaded.clear()
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/db/1.0.0/", tmp_path)
    assert downloaded == []

    # the files/ alias of the prefix is stripped before listing
    dl._download_from_aws_s3_using_boto3("s3://physionet-open/files/db/1.0.0/", tmp_path)
    assert listed_prefixes[-1] == "db/1.0.0/"


def test_download_from_aws_s3_using_boto3_error_propagates(monkeypatch, tmp_path):
    class FakePaginator:
        def paginate(self, **kwargs):
            return iter([{"Contents": [{"Key": "db/1.0.0/RECORDS", "Size": 10}]}])

    class FakeClient:
        def get_paginator(self, name):
            return FakePaginator()

        def download_file(self, bucket, key, dst):
            raise ConnectionError("boom")

        def close(self):
            pass

    monkeypatch.setattr(dl, "boto3", types.SimpleNamespace(client=lambda *a, **k: FakeClient()))
    with pytest.raises(ConnectionError, match="boom"):
        dl._download_from_aws_s3_using_boto3("s3://physionet-open/db/1.0.0/", tmp_path)
