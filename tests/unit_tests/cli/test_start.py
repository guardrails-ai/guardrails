import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import typer

from guardrails.cli.start import start


def _run_start_with_stub(stub_start_api, **kwargs):
    stub_module = ModuleType("guardrails_api.cli.start")
    stub_module.start = stub_start_api  # type: ignore[attr-defined]
    parent_pkg = ModuleType("guardrails_api")
    cli_pkg = ModuleType("guardrails_api.cli")

    with patch.dict(
        sys.modules,
        {
            "guardrails_api": parent_pkg,
            "guardrails_api.cli": cli_pkg,
            "guardrails_api.cli.start": stub_module,
        },
    ), patch("guardrails.cli.start.api_is_installed", return_value=True), patch(
        "guardrails.cli.start.version", return_value="0.4.0"
    ), patch("guardrails.cli.start.version_warnings_if_applicable"), patch(
        "guardrails.cli.start.trace_if_enabled"
    ):
        defaults = {
            "env": "",
            "config": "",
            "port": 8000,
            "watch": False,
            "env_override": False,
            "middleware": "",
        }
        defaults.update(kwargs)
        start(**defaults)


def test_start_filters_unsupported_kwargs_and_warns():
    called_with = {}

    def stub_start(env: str = "", port: int = 8000):
        called_with["env"] = env
        called_with["port"] = port

    with patch("guardrails.cli.start.logger") as mock_logger:
        _run_start_with_stub(stub_start, env=".env", port=9000, env_override=True)

    assert called_with == {"env": ".env", "port": 9000}
    assert any(
        "env_override" in str(call) for call in mock_logger.warning.call_args_list
    )


def test_start_fails_when_unsupported_middleware_or_config_provided():
    def stub_start(env: str = "", port: int = 8000):
        pass

    with pytest.raises(typer.Exit) as exc_info:
        _run_start_with_stub(stub_start, middleware="auth.py")
    assert exc_info.value.exit_code == 1

    with pytest.raises(typer.Exit) as exc_info:
        _run_start_with_stub(stub_start, config="config.py")
    assert exc_info.value.exit_code == 1
