import hashlib
from pathlib import Path
import pytest
from inferencex import prepare_families as prep


def test_verified_install_rejects_tampering(tmp_path):
    downloaded=tmp_path/"source";target=tmp_path/"model"
    target.write_bytes(b"existing")
    downloaded.write_bytes(b"bad")
    expected=hashlib.sha256(b"verified").hexdigest()
    with pytest.raises(ValueError,match="checksum"):
        prep.install_verified(downloaded,target,expected)
    assert target.read_bytes()==b"existing"
    downloaded.write_bytes(b"verified")
    prep.install_verified(downloaded,target,expected)
    assert target.read_bytes()==b"verified"
    assert not list(tmp_path.glob("*.tmp"))


def test_distilbert_preparation_pins_revision_and_reuses_verified_files(tmp_path,monkeypatch):
    dir_models=tmp_path/"models";dir_models.mkdir()
    sources=tmp_path/"downloads";sources.mkdir()
    contents={"model.safetensors":b"fixture weights","vocab.txt":b"fixture vocabulary"}
    known={k:(prep.DISTILBERT_FILES[k][0],hashlib.sha256(v).hexdigest()) for k,v in contents.items()}
    for name,content in contents.items():(sources/name).write_bytes(content)
    monkeypatch.setattr(prep,"DISTILBERT_FILES",known)
    calls=[]
    def download(repo,name,revision):
        calls.append((repo,name,revision));return sources/name
    m,v=prep.prepare_distilbert(dir_models,download)
    assert m.read_bytes()==contents["model.safetensors"] and v.read_bytes()==contents["vocab.txt"]
    assert all(repo==prep.DISTILBERT_REPO and revision=="714eb0fa89d2f80546fda750413ed43d93601a13" for repo,_,revision in calls)
    assert len(calls)==2
    prep.prepare_distilbert(dir_models,download)
    assert len(calls)==2
