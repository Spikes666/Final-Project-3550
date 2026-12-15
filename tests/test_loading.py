import pandas as pd
import pytest

from datalens.loading import (
    MAX_DOWNLOAD_BYTES,
    load_dataframe,
    load_dataframe_from_url,
)


def test_load_csv(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(path, index=False)

    df = load_dataframe(str(path))

    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_load_json(tmp_path):
    path = tmp_path / "data.json"
    pd.DataFrame({"a": [1, 2]}).to_json(path, orient="records")

    df = load_dataframe(str(path))

    assert list(df["a"]) == [1, 2]


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "data.exe"
    path.write_text("not a dataset")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_dataframe(str(path))


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/data.csv",
    ],
)
def test_url_loader_rejects_non_http_schemes(url):
    with pytest.raises(ValueError, match="http"):
        load_dataframe_from_url(url)


def test_url_loader_rejects_private_and_metadata_addresses(monkeypatch):
    import socket

    def fake_getaddrinfo(host, *args, **kwargs):
        targets = {
            "localhost": "127.0.0.1",
            "metadata.internal": "169.254.169.254",
            "my-private-service": "10.0.0.5",
        }
        return [(socket.AF_INET, None, None, "", (targets[host], 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    for host in ["localhost", "metadata.internal", "my-private-service"]:
        with pytest.raises(ValueError, match="non-public address"):
            load_dataframe_from_url(f"http://{host}/data.csv")


def test_url_loader_rejects_unresolvable_host(monkeypatch):
    import socket

    def fake_getaddrinfo(host, *args, **kwargs):
        raise socket.gaierror("not found")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    with pytest.raises(ValueError, match="resolve"):
        load_dataframe_from_url("http://no-such-host.example/data.csv")


def test_url_loader_parses_downloaded_csv(monkeypatch):
    import socket

    import datalens.loading as loading

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda host, *a, **k: [(socket.AF_INET, None, None, "", ("93.184.216.34", 0))]
    )

    csv_bytes = b"a,b\n1,x\n2,y\n"

    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield csv_bytes

    monkeypatch.setattr(loading.requests, "get", lambda *a, **k: FakeResponse())

    df = load_dataframe_from_url("https://example.com/data.csv")

    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_url_loader_enforces_size_cap(monkeypatch):
    import socket

    import datalens.loading as loading

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda host, *a, **k: [(socket.AF_INET, None, None, "", ("93.184.216.34", 0))]
    )

    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            chunk = b"x" * chunk_size
            total = 0
            while total <= MAX_DOWNLOAD_BYTES:
                total += len(chunk)
                yield chunk

    monkeypatch.setattr(loading.requests, "get", lambda *a, **k: FakeResponse())

    with pytest.raises(ValueError, match="import limit"):
        load_dataframe_from_url("https://example.com/huge.csv")
