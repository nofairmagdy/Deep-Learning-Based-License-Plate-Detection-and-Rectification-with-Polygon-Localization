import io

import pytest

from app.services.storage import LocalImageStorage, S3ImageStorage, StorageError


def test_local_roundtrip_with_random_private_keys(tmp_path):
    st = LocalImageStorage(tmp_path / "img")
    key = st.save(b"data", "png")
    assert len(key) == 36 and key.endswith(".png") and st.load(key) == b"data"
    assert (tmp_path / "img" / key).stat().st_mode & 0o077 == 0
    st.delete(key)
    with pytest.raises(StorageError):
        st.load(key)


@pytest.mark.parametrize(
    "key", ["../../etc/passwd", "/etc/passwd", "a.png", "0" * 32 + ".exe", "", "..%2f" + "0" * 32 + ".png"]
)
def test_keys_cannot_escape_the_storage_root(tmp_path, key):
    with pytest.raises(StorageError):
        LocalImageStorage(tmp_path).load(key)


def test_unsupported_extension(tmp_path):
    with pytest.raises(StorageError):
        LocalImageStorage(tmp_path).save(b"x", "svg")


class StubS3:
    def __init__(self):
        self.objects, self.puts = {}, []

    def put_object(self, **kw):
        self.puts.append(kw)
        self.objects[kw["Key"]] = kw["Body"]

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)


def test_s3_storage_uses_prefix_and_server_side_encryption():
    s3 = StubS3()
    st = S3ImageStorage("bucket", "review/", client=s3)
    key = st.save(b"img", "jpg")
    assert s3.puts[0]["Key"] == "review/" + key and s3.puts[0]["ServerSideEncryption"] == "AES256"
    assert st.load(key) == b"img"
    st.delete(key)
    with pytest.raises(StorageError):
        st.load(key)
