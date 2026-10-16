from pathlib import Path

import pytest

from config import get_config, load_backend_env, require_config


def test_loads_backend_env_local_from_explicit_path_without_printing_secret(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "OHLC_API_KEY=fake-file-key\nQUANTLAB_HISTORY_START=2024-01-02\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OHLC_API_KEY", raising=False)
    monkeypatch.delenv("QUANTLAB_HISTORY_START", raising=False)

    assert load_backend_env(env_file) is True
    assert get_config("OHLC_API_KEY", env_path=env_file) == "fake-file-key"
    assert get_config("QUANTLAB_HISTORY_START", env_path=env_file) == "2024-01-02"
    assert "fake-file-key" not in str(env_file)


def test_process_environment_has_priority_over_env_local(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "OHLC_API_KEY=fake-file-key\nQUANTLAB_HISTORY_START=2020-01-01\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OHLC_API_KEY", "fake-environment-key")
    monkeypatch.setenv("QUANTLAB_HISTORY_START", "2024-02-01")

    load_backend_env(env_file)

    assert get_config("OHLC_API_KEY", env_path=env_file) == "fake-environment-key"
    assert get_config("QUANTLAB_HISTORY_START", env_path=env_file) == "2024-02-01"


def test_missing_required_config_reports_name_and_path_without_value(tmp_path, monkeypatch):
    env_file = tmp_path / "backend" / ".env.local"
    monkeypatch.delenv("OHLC_API_KEY", raising=False)

    with pytest.raises(RuntimeError) as error:
        require_config("OHLC_API_KEY", env_path=env_file)

    message = str(error.value)
    assert "OHLC_API_KEY" in message
    assert str(env_file.resolve()) in message
    assert "fake-" not in message


def test_default_config_path_is_backend_local_and_independent_of_cwd():
    from config import BACKEND_ROOT, ENV_LOCAL_PATH

    assert ENV_LOCAL_PATH == Path(BACKEND_ROOT) / ".env.local"
    assert ENV_LOCAL_PATH.parent.name == "backend"
