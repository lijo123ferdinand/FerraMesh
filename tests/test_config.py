"""Config loader tests.

Locks in the source-precedence contract: env vars override the YAML file.
This guards against a regression where YAML was passed as init kwargs and
silently outranked env vars (so FERRAMESH_CACHE__ENABLED=false was ignored).
"""

from __future__ import annotations

from textwrap import dedent

import pytest

from gateway.config import load_settings


@pytest.fixture(autouse=True)
def _restore_config_file_env(monkeypatch):
    # load_settings() exports FERRAMESH_CONFIG_FILE into os.environ and leaves it
    # there. Registering the variable with monkeypatch restores it on teardown;
    # otherwise every later test that builds Settings() reads our tmp YAML.
    monkeypatch.setenv("FERRAMESH_CONFIG_FILE", "")


def _write_yaml(tmp_path, body: str) -> str:
    p = tmp_path / "config.yaml"
    p.write_text(dedent(body))
    return str(p)


def test_yaml_values_load(tmp_path, monkeypatch):
    cfg = _write_yaml(
        tmp_path,
        """
        cache:
          enabled: true
          similarity_threshold: 0.9
        routing:
          strategy: cost_aware
        """,
    )
    monkeypatch.delenv("FERRAMESH_CACHE__ENABLED", raising=False)
    s = load_settings(cfg)
    assert s.cache.enabled is True
    assert s.cache.similarity_threshold == 0.9
    assert s.routing.strategy == "cost_aware"


def test_env_overrides_yaml(tmp_path, monkeypatch):
    cfg = _write_yaml(
        tmp_path,
        """
        cache:
          enabled: true
        routing:
          strategy: round_robin
        """,
    )
    # Env must WIN over the file value.
    monkeypatch.setenv("FERRAMESH_CACHE__ENABLED", "false")
    monkeypatch.setenv("FERRAMESH_ROUTING__STRATEGY", "least_latency")
    s = load_settings(cfg)
    assert s.cache.enabled is False
    assert s.routing.strategy == "least_latency"


def test_defaults_when_no_file(monkeypatch):
    monkeypatch.delenv("FERRAMESH_CONFIG_FILE", raising=False)
    s = load_settings(None)
    # Falls back to model defaults.
    assert s.routing.strategy == "round_robin"
    assert s.cache.enabled is True


def test_duplicate_provider_names_rejected(tmp_path):
    cfg = _write_yaml(
        tmp_path,
        """
        providers:
          - name: dup
            type: mock
          - name: dup
            type: mock
        """,
    )
    from pydantic import ValidationError

    with pytest.raises(ValidationError):  # pydantic wraps our duplicate-name ValueError
        load_settings(cfg)
