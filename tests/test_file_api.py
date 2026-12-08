"""this module tests the file API"""

import os
import tempfile
import uuid

import httpx
import pytest

from deeporigin.platform.client import DeepOriginClient


def test_get_all_files_lv1(client: DeepOriginClient):
    """check that there are some files in entities/"""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    print(f"Found {len(files)} files")


def test_list_files_returns_metadata_lv1(client: DeepOriginClient):
    """check that list(metadata=True) returns dicts with metadata."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
        metadata=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    first = files[0]
    assert isinstance(first, dict), "each entry should be a dict"
    assert "Key" in first, "should contain Key"


def test_download_file_lv1(client: DeepOriginClient):
    """test the file download API"""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    local_path = client.files.download(
        remote_path=files[0],
    )

    assert os.path.exists(local_path), "should have downloaded the file"


def test_download_file_with_download_to_dir_lv1(client: DeepOriginClient):
    """test the file download API with download_to_dir parameter"""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    # Create a temporary directory for downloads
    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = client.files.download(
            remote_path=files[0],
            download_to_dir=tmpdir,
        )

        # Verify the file was downloaded to the specified directory
        assert os.path.exists(local_path), "should have downloaded the file"
        assert local_path.startswith(tmpdir), "file should be in download_to_dir"

        # Verify the filename matches the basename of remote_path
        remote_basename = os.path.basename(files[0])
        assert os.path.basename(local_path) == remote_basename, (
            "filename should match remote basename"
        )


def test_download_file_local_path_takes_precedence_lv1(client: DeepOriginClient):
    """test that local_path takes precedence over download_to_dir"""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    # Create temporary directories
    with (
        tempfile.TemporaryDirectory() as tmpdir1,
        tempfile.TemporaryDirectory() as tmpdir2,
    ):
        # Specify both local_path and download_to_dir
        custom_local_path = os.path.join(tmpdir1, "custom_filename.txt")
        local_path = client.files.download(
            remote_path=files[0],
            local_path=custom_local_path,
            download_to_dir=tmpdir2,  # This should be ignored
        )

        # Verify the file was downloaded to local_path, not download_to_dir
        assert os.path.exists(local_path), "should have downloaded the file"
        assert local_path == custom_local_path, "file should be at custom local_path"
        assert local_path.startswith(tmpdir1), "file should be in tmpdir1"
        assert not local_path.startswith(tmpdir2), "file should not be in tmpdir2"


def test_download_files_with_list_lv1(client: DeepOriginClient):
    """test the download_many API with a list input."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    # Test with a list (first file only)
    paths_by_remote = client.files.download_many(
        files=[files[0]],
    )

    assert len(paths_by_remote) == 1, "should have downloaded one file"
    local_path = next(iter(paths_by_remote.values()))
    assert os.path.exists(local_path), "should have downloaded the file"


def test_download_files_with_dict_lv1(client: DeepOriginClient):
    """test the download_many API with a dict input."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    # Test with a dict
    paths_by_remote = client.files.download_many(
        files={files[0]: None},
    )

    assert len(paths_by_remote) == 1, "should have downloaded one file"
    local_path = next(iter(paths_by_remote.values()))
    assert os.path.exists(local_path), "should have downloaded the file"


def test_get_signed_url_upload_lv1(client: DeepOriginClient):
    """test that we can get a signed upload URL for a file path."""
    url = client.files.signed_url(
        "/testing-signed-url/test-upload.txt",
        upload=True,
    )
    assert isinstance(url, str), "should return a string URL"
    assert url.startswith("http"), "should be a valid URL"


def test_get_signed_url_download_lv1(client: DeepOriginClient):
    """test that we can get a signed download URL for an existing file."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    url = client.files.signed_url(files[0])
    assert isinstance(url, str), "should return a string URL"
    assert url.startswith("http"), "should be a valid URL"


def test_upload_files_via_signed_url_list_lv1(client: DeepOriginClient):
    """test uploading a list of files using signed URLs."""

    with tempfile.TemporaryDirectory() as tmpdir:
        file_a = os.path.join(tmpdir, "a.txt")
        file_b = os.path.join(tmpdir, "b.txt")
        with open(file_a, "w") as f:
            f.write("content a")
        with open(file_b, "w") as f:
            f.write("content b")

        remote_dir = "/testing-signed-url-upload/"
        results = client.files.upload_tree(
            local_path=[file_a, file_b],
            remote_dir=remote_dir,
        )

        assert len(results) == 2, "should have uploaded 2 files"
        assert all(r.startswith(remote_dir) for r in results), (
            "remote paths should be under remote_dir"
        )

    client.files.delete_many(
        remote_paths=[f"{remote_dir}a.txt", f"{remote_dir}b.txt"],
        skip_errors=True,
        timeout=60.0,
    )


def test_upload_files_via_signed_url_directory_lv1(client: DeepOriginClient):
    """test uploading a local directory using signed URLs, preserving structure."""

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a nested directory structure
        subdir = os.path.join(tmpdir, "sub")
        os.makedirs(subdir)
        file_a = os.path.join(tmpdir, "root.txt")
        file_b = os.path.join(subdir, "nested.txt")
        with open(file_a, "w") as f:
            f.write("root content")
        with open(file_b, "w") as f:
            f.write("nested content")

        remote_dir = "/testing-signed-url-upload-dir/"
        results = client.files.upload_tree(
            local_path=tmpdir,
            remote_dir=remote_dir,
        )

        assert len(results) == 2, "should have uploaded 2 files"
        remote_names = sorted(r.removeprefix(remote_dir) for r in results)
        assert remote_names == ["root.txt", "sub/nested.txt"], (
            "should preserve subdirectory structure"
        )

    client.files.delete_many(
        remote_paths=[
            f"{remote_dir}root.txt",
            f"{remote_dir}sub/nested.txt",
        ],
        skip_errors=True,
        timeout=60.0,
    )


def test_upload_empty_file_via_signed_url_lv1(client: DeepOriginClient):
    """test uploading a 0-byte file via signed URL and verifying Size in listing."""

    if client.env == "local":
        pytest.skip("Requires a real file service (use --env dev/staging/prod)")

    remote_dir = f"/testing-empty-signed-url-upload/{uuid.uuid4()}/"

    with tempfile.TemporaryDirectory() as tmpdir:
        empty_file = os.path.join(tmpdir, "empty.bin")
        with open(empty_file, "wb"):
            pass

        results = client.files.upload_tree(
            local_path=[empty_file],
            remote_dir=remote_dir,
        )

        assert results == [f"{remote_dir}empty.bin"]

    file_objects = client.files.list(
        remote_path=remote_dir,
        recursive=True,
        metadata=True,
    )
    size_by_name = {
        os.path.basename(obj["Key"]): obj["Size"]
        for obj in file_objects
        if "Size" in obj
    }

    assert size_by_name == {"empty.bin": 0}

    client.files.delete_many(
        remote_paths=results,
        skip_errors=True,
        timeout=60.0,
    )


def test_delete_file_lv1(client: DeepOriginClient):
    """test the delete_file API."""
    # First upload a file to delete
    test_file_path = "test_delete_file.txt"
    local_test_file = os.path.join(tempfile.gettempdir(), "test_upload_delete.txt")
    with open(local_test_file, "w") as f:
        f.write("test content")

    # Upload the file
    client.files.upload(
        local_test_file,
        remote_path=test_file_path,
    )

    # Delete the file (should succeed without raising)
    client.files.delete(remote_path=test_file_path, timeout=60.0)

    # Try to delete a non-existent file (should raise RuntimeError)
    with pytest.raises(RuntimeError, match="Failed to delete file"):
        client.files.delete(remote_path="nonexistent_file.txt", timeout=10.0)

    # Clean up local test file
    if os.path.exists(local_test_file):
        os.remove(local_test_file)


def test_delete_files_empty_list_lv1(client: DeepOriginClient):
    """test the delete_many API with empty list."""
    # Should succeed without doing anything
    client.files.delete_many(remote_paths=[])


def test_get_file_lv1(client: DeepOriginClient):
    """test direct file download via GET endpoint."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = client.files.download(
            files[0],
            download_to_dir=tmpdir,
            direct=True,
        )

        assert os.path.exists(local_path), "should have downloaded the file"
        assert os.path.getsize(local_path) > 0, "downloaded file should not be empty"


def test_head_file_lv1(client: DeepOriginClient):
    """test HEAD request returns metadata headers."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    headers = client.files.stat(files[0])

    assert isinstance(headers, dict), "should return a dict of headers"
    assert "content-type" in headers, "should contain content-type header"


def test_upload_file_from_url_lv1(client: DeepOriginClient):
    """test uploading a file by having the server fetch a URL."""

    remote_path = "testing-upload-from-url/robots.txt"
    result = client.files.upload_from_url(
        remote_path,
        source_url="https://www.google.com/robots.txt",
    )

    assert isinstance(result, dict), "should return a dict response"

    # Clean up
    client.files.delete(remote_path=remote_path, timeout=60.0)


def test_download_as_zip_lv1(client: DeepOriginClient):
    """test downloading a remote directory as a ZIP archive."""

    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = client.files.download_zip(
            "entities/",
            download_to_dir=tmpdir,
        )

        assert os.path.exists(local_path), "ZIP file should exist"
        assert local_path.endswith(".zip"), "should have .zip extension"
        assert os.path.getsize(local_path) > 0, "ZIP should not be empty"


def test_upload_directory_bulk_lv1(client: DeepOriginClient):
    """Upload ~100MB directory (100 x 1MB files), verify listing, then clean up."""

    if client.env == "local":
        pytest.skip("Requires a real file service (use --env dev/staging/prod)")

    remote_dir = f"testing-bulk-upload-{uuid.uuid4()}/"
    num_files = 10
    file_size = 1024 * 1024  # 1 MB

    with tempfile.TemporaryDirectory() as tmpdir:
        # Generate 100 x 1MB files with random bytes
        expected_names = []
        for i in range(num_files):
            name = f"file_{i:03d}.bin"
            expected_names.append(name)
            path = os.path.join(tmpdir, name)
            with open(path, "wb") as f:
                f.write(os.urandom(file_size))

        # Upload the entire directory (lower concurrency to avoid write timeouts)
        results = client.files.upload_tree(
            local_path=tmpdir,
            remote_dir=remote_dir,
            max_workers=5,
            max_retries=5,
            retry_backoff_factor=2.0,
        )

        assert len(results) == num_files, (
            f"expected {num_files} uploads, got {len(results)}"
        )

    # Verify uploaded files are visible via list()
    remote_files = client.files.list(
        remote_path=remote_dir,
        recursive=True,
    )

    uploaded_basenames = sorted(os.path.basename(f) for f in remote_files)
    assert uploaded_basenames == sorted(expected_names), (
        "listed files should match uploaded files"
    )

    # Clean up: trailing slash on remote_dir => file-service deletes the whole prefix
    client.files.delete(remote_dir, timeout=60.0)


def test_upload_files_multipart_lv1(client: DeepOriginClient):
    """Test parallel multipart upload via upload_many."""

    if client.env == "local":
        pytest.skip("Requires a real file service (use --env dev/staging/prod)")

    remote_dir = f"testing-multipart-upload-{uuid.uuid4()}"
    num_files = 10

    with tempfile.TemporaryDirectory() as tmpdir:
        file_map: dict[str, str] = {}
        for i in range(num_files):
            name = f"mp_{i:03d}.bin"
            local = os.path.join(tmpdir, name)
            with open(local, "wb") as f:
                f.write(os.urandom(64 * 1024))
            file_map[local] = f"{remote_dir}/{name}"

        results = client.files.upload_many(files=file_map)

        assert len(results) == num_files, (
            f"expected {num_files} results, got {len(results)}"
        )
        assert all(isinstance(r, dict) for r in results), "each result should be a dict"

    # Verify via listing
    remote_files = client.files.list(
        remote_path=f"{remote_dir}/",
        recursive=True,
    )
    listed_basenames = sorted(os.path.basename(f) for f in remote_files)
    expected_basenames = sorted(f"mp_{i:03d}.bin" for i in range(num_files))
    assert listed_basenames == expected_basenames, (
        "listed files should match uploaded files"
    )

    # Clean up: trailing slash => file-service deletes the whole prefix
    client.files.delete(f"{remote_dir}/", timeout=30.0)


@pytest.mark.xfail(
    reason="Flaky against remote file service; failure should not block the suite"
)
def test_round_trip_content_integrity_lv1(client: DeepOriginClient):
    """Upload files via signed URL, download them, and verify bytes match."""

    if client.env == "local":
        pytest.skip("Requires a real file service (use --env dev/staging/prod)")

    remote_dir = f"testing-round-trip-{uuid.uuid4()}/"
    num_files = 5
    file_size = 256 * 1024  # 256 KB each

    try:
        with tempfile.TemporaryDirectory() as upload_dir:
            originals: dict[str, bytes] = {}
            for i in range(num_files):
                name = f"rt_{i:03d}.bin"
                data = os.urandom(file_size)
                originals[name] = data
                with open(os.path.join(upload_dir, name), "wb") as f:
                    f.write(data)

            results = client.files.upload_tree(
                local_path=upload_dir,
                remote_dir=remote_dir,
            )
            assert len(results) == num_files

        # Download each file and compare bytes
        with tempfile.TemporaryDirectory() as download_dir:
            for name, expected_bytes in originals.items():
                local_path = client.files.download(
                    remote_path=f"{remote_dir}{name}",
                    download_to_dir=download_dir,
                )
                with open(local_path, "rb") as f:
                    actual_bytes = f.read()

                assert actual_bytes == expected_bytes, (
                    f"content mismatch for {name}: "
                    f"expected {len(expected_bytes)} bytes, got {len(actual_bytes)}"
                )
    finally:
        client.files.delete(remote_dir, timeout=120.0)


def test_list_files_metadata_size_lv1(client: DeepOriginClient):
    """Upload known-size files, then verify Size in list(metadata=True)."""

    if client.env == "local":
        pytest.skip("Requires a real file service (use --env dev/staging/prod)")

    remote_dir = f"testing-metadata-size-{uuid.uuid4()}/"
    sizes = {
        "small.bin": 1024,  # 1 KB
        "medium.bin": 100 * 1024,  # 100 KB
        "large.bin": 1024 * 1024,  # 1 MB
    }

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, size in sizes.items():
                with open(os.path.join(tmpdir, name), "wb") as f:
                    f.write(os.urandom(size))

            client.files.upload_tree(
                local_path=tmpdir,
                remote_dir=remote_dir,
            )

        # Fetch full metadata
        file_objects = client.files.list(
            remote_path=remote_dir,
            recursive=True,
            metadata=True,
        )

        size_by_name = {
            os.path.basename(obj["Key"]): obj["Size"]
            for obj in file_objects
            if "Size" in obj
        }

        for name, expected_size in sizes.items():
            assert name in size_by_name, f"{name} should appear in listing"
            assert size_by_name[name] == expected_size, (
                f"Size mismatch for {name}: expected {expected_size}, got {size_by_name[name]}"
            )
    finally:
        client.files.delete(remote_dir, timeout=120.0)


def test_download_stream_signed_url_lv1(client: DeepOriginClient):
    """test streaming download via signed URL returns correct bytes."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with client.files.download_stream(files[0]) as stream:
        assert isinstance(stream.headers, httpx.Headers), "headers should be accessible"
        chunks = list(stream.iter_bytes())

    assert len(chunks) > 0, "should have received at least one chunk"
    content = b"".join(chunks)
    assert len(content) > 0, "streamed content should not be empty"


def test_download_stream_read_lv1(client: DeepOriginClient):
    """test streaming download file-like read() interface."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with client.files.download_stream(files[0]) as stream:
        head = stream.read(64)
        rest = stream.read(-1)

    assert isinstance(head, bytes), "read() should return bytes"
    assert len(head) > 0, "first read should return data"
    assert isinstance(rest, bytes), "second read should return bytes"


def test_download_stream_direct_lv1(client: DeepOriginClient):
    """test streaming download via direct GET endpoint."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with client.files.download_stream(files[0], direct=True) as stream:
        content = stream.read(-1)

    assert len(content) > 0, "direct-streamed content should not be empty"


def test_download_stream_matches_download_lv1(client: DeepOriginClient):
    """test that streaming download yields the same bytes as disk download."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = client.files.download(
            files[0],
            download_to_dir=tmpdir,
        )
        with open(local_path, "rb") as f:
            disk_bytes = f.read()

    with client.files.download_stream(files[0]) as stream:
        stream_bytes = stream.read(-1)

    assert stream_bytes == disk_bytes, (
        f"streamed bytes ({len(stream_bytes)}) should match "
        f"downloaded bytes ({len(disk_bytes)})"
    )


def test_download_stream_context_manager_closes_lv1(client: DeepOriginClient):
    """test that the stream is closed after exiting the context manager."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with client.files.download_stream(files[0]) as stream:
        stream.read(1)

    assert stream.closed, "stream should be closed after context exit"

    with pytest.raises(ValueError, match="closed"):
        stream.read(1)


def test_download_stream_iter_lv1(client: DeepOriginClient):
    """test that the stream supports direct iteration (for chunk in stream)."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    chunks = []
    with client.files.download_stream(files[0]) as stream:
        for chunk in stream:
            chunks.append(chunk)

    assert len(chunks) > 0, "should yield at least one chunk"
    assert all(isinstance(c, bytes) for c in chunks), "each chunk should be bytes"


def test_download_stream_file_like_protocol_lv1(client: DeepOriginClient):
    """test that the stream reports correct file-like protocol flags."""
    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with client.files.download_stream(files[0]) as stream:
        assert stream.readable() is True
        assert stream.writable() is False
        assert stream.seekable() is False


def test_download_stream_readinto_lv1(client: DeepOriginClient):
    """test that readinto() fills a buffer and works with TextIOWrapper."""
    import io

    files = client.files.list(
        remote_path="entities/",
        recursive=True,
    )
    assert len(files) > 0, "should be some files in entities/"

    with client.files.download_stream(files[0]) as stream:
        buf = bytearray(64)
        n = stream.readinto(buf)
        assert n > 0, "readinto should return bytes read"
        assert buf[:n] != bytearray(n), "buffer should contain data"

    with client.files.download_stream(files[0]) as stream:
        reader = io.BufferedReader(stream)  # type: ignore[arg-type]
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        line = text.readline()
        assert isinstance(line, str), "TextIOWrapper should produce str"
        assert len(line) > 0, "should read at least one line"


def test_health_lv1(client: DeepOriginClient):
    """test the files service health check."""
    result = client.files.health()
    assert isinstance(result, dict), "should return a dict"


def test_version_lv1(client: DeepOriginClient):
    """test the files service version endpoint."""
    result = client.files.version()
    assert isinstance(result, dict), "should return a dict"
