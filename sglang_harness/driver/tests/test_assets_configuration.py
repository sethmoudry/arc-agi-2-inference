"""Check dataset resolution before the host installer creates mount links."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

SPEC = importlib.util.spec_from_file_location('host_assets_configuration', Path(__file__).resolve().parents[1]/'host_driver.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def test_host_resolves_the_published_name_from_its_pinned_manifest(tmp_path):
    path = tmp_path/'asset-manifest.json'
    path.write_text(json.dumps({'dataset':'owner/published-assets'}))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    kernel = SimpleNamespace(ASSETS_DATASET='', ASSET_MANIFEST_SHA256=pin)
    assert DRIVER.configure_assets_dataset(kernel, path) == 'owner/published-assets'
    assert kernel.ASSETS_DATASET == 'owner/published-assets'
    assert DRIVER.configure_assets_dataset(kernel, path) == kernel.ASSETS_DATASET


def test_host_rejects_a_different_configured_dataset(tmp_path):
    path = tmp_path/'asset-manifest.json'
    path.write_text(json.dumps({'dataset':'owner/published-assets'}))
    kernel = SimpleNamespace(ASSETS_DATASET='owner/other', ASSET_MANIFEST_SHA256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match='configured assets dataset differs'):
        DRIVER.configure_assets_dataset(kernel, path)


def test_host_checks_the_manifest_pin_before_it_uses_the_dataset(tmp_path):
    path = tmp_path/'asset-manifest.json'
    path.write_text('{"dataset":"owner/changed"}')
    kernel = SimpleNamespace(ASSETS_DATASET='', ASSET_MANIFEST_SHA256='0'*64)
    with pytest.raises(RuntimeError, match='manifest SHA-256 differs'):
        DRIVER.configure_assets_dataset(kernel, path)
    assert kernel.ASSETS_DATASET == ''


def test_budget_requires_an_explicit_instance(monkeypatch):
    monkeypatch.setattr(DRIVER, 'INSTANCE_ID', None)
    with pytest.raises(RuntimeError, match='instance-id'):
        DRIVER.budget('check')


def test_budget_uses_the_selected_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(DRIVER, 'ROOT', tmp_path)
    monkeypatch.setattr(DRIVER, 'INSTANCE_ID', '42')
    monkeypatch.setattr(DRIVER, 'VAST_CLI', 'vastai')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps({'id':42, 'duration':10, 'dph_total':1,
            'actual_status':'running', 'num_gpus':4, 'gpu_name':'L4'}))
    monkeypatch.setattr(DRIVER.subprocess, 'run', run)
    assert DRIVER.budget('check')['id'] == 42
    assert calls == [['vastai', 'show', 'instance', '42', '--raw']]
