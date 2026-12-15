"""Load tabular datasets of various file types into pandas DataFrames."""

from __future__ import annotations

import io
import ipaddress
import socket
from urllib.parse import urlparse

import pandas as pd
import requests

SUPPORTED_EXTENSIONS = ("csv", "tsv", "xlsx", "xls", "json", "parquet")

MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
DOWNLOAD_TIMEOUT_SECONDS = 20
USER_AGENT = "DataLens/1.0 (+dataset import; https://github.com/)"


def _parse_buffer(buffer, ext: str) -> pd.DataFrame:
    ext = ext.lower()
    if ext == "csv":
        return pd.read_csv(buffer)
    if ext == "tsv":
        return pd.read_csv(buffer, sep="\t")
    if ext in ("xlsx", "xls"):
        return pd.read_excel(buffer)
    if ext == "json":
        return pd.read_json(buffer)
    if ext == "parquet":
        return pd.read_parquet(buffer)

    raise ValueError(
        f"Unsupported file type '.{ext}'. Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def load_dataframe(file) -> pd.DataFrame:
    """Load a DataFrame from an uploaded file-like object or path.

    Dispatches on file extension. `file` may be a path string or an
    object with `.name` and file-like read support (e.g. Streamlit's
    UploadedFile).
    """
    name = getattr(file, "name", str(file))
    ext = name.rsplit(".", 1)[-1]
    return _parse_buffer(file, ext)


def _assert_url_is_safe(url: str) -> None:
    """Raise ValueError for anything that isn't a plain public http(s) URL.

    This guards against server-side request forgery: without it, a pasted
    URL could make this server fetch an internal service or cloud metadata
    endpoint (e.g. 169.254.169.254) instead of a public dataset.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are supported.")
    if not parsed.hostname:
        raise ValueError("That URL has no host to connect to.")

    try:
        addrinfo = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Couldn't resolve host '{parsed.hostname}': {exc}") from exc

    for *_rest, sockaddr in addrinfo:
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global:
            raise ValueError(
                f"'{parsed.hostname}' resolves to a non-public address ({ip}); refusing to fetch it."
            )


def load_dataframe_from_url(url: str) -> pd.DataFrame:
    """Download a dataset from a direct URL and load it into a DataFrame.

    Validates the URL resolves to a public address (not localhost, a
    private network, or a cloud metadata endpoint) and caps the download
    size before handing the bytes to the usual per-extension parser.
    """
    _assert_url_is_safe(url)

    ext = urlparse(url).path.rsplit(".", 1)[-1]
    if ext.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Can't tell the file type from that URL. Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=DOWNLOAD_TIMEOUT_SECONDS,
        stream=True,
    )
    response.raise_for_status()

    buffer = io.BytesIO()
    downloaded = 0
    for chunk in response.iter_content(chunk_size=65536):
        downloaded += len(chunk)
        if downloaded > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"That file is larger than the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB import limit.")
        buffer.write(chunk)
    buffer.seek(0)

    return _parse_buffer(buffer, ext)


def dataframe_to_download_bytes(df: pd.DataFrame, ext: str = "csv") -> bytes:
    """Serialize a DataFrame back to bytes for a Streamlit download button."""
    buffer = io.BytesIO()
    if ext == "csv":
        buffer.write(df.to_csv(index=False).encode("utf-8"))
    elif ext == "json":
        buffer.write(df.to_json(orient="records").encode("utf-8"))
    else:
        raise ValueError(f"Unsupported export type '.{ext}'")
    return buffer.getvalue()
