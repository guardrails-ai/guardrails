import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import typer
from typer.testing import CliRunner

from guardrails.cli.guardrails import guardrails
from guardrails.cli.start import start as cli_start


class TestStart:
    def _make_start_api_mock(self, mocker, api_version="0.3.0"):
        """Set up the common mocks needed for start command tests."""
        mocker.patch("guardrails.cli.start.api_is_installed", return_value=True)
        mocker.patch("guardrails.cli.start.version", return_value=api_version)
        mocker.patch("guardrails.cli.start.version_warnings_if_applicable")
        mocker.patch("guardrails.cli.start.trace_if_enabled")

        mock_start_api = MagicMock()
        mocker.patch.dict(
            "sys.modules",
            {
                "guardrails_api": MagicMock(),
                "guardrails_api.cli": MagicMock(),
                "guardrails_api.cli.start": MagicMock(start=mock_start_api),
            },
        )
        return mock_start_api

    def test_installs_guardrails_api_if_not_present(self, mocker):
        mocker.patch("guardrails.cli.start.api_is_installed", return_value=False)
        mock_installer = mocker.patch("guardrails.cli.start.installer_process")
        mocker.patch("guardrails.cli.start.version", return_value="0.3.0")
        mocker.patch("guardrails.cli.start.version_warnings_if_applicable")
        mocker.patch("guardrails.cli.start.trace_if_enabled")
        mocker.patch.dict(
            "sys.modules",
            {
                "guardrails_api": MagicMock(),
                "guardrails_api.cli": MagicMock(),
                "guardrails_api.cli.start": MagicMock(start=MagicMock()),
            },
        )

        runner = CliRunner()
        runner.invoke(guardrails, ["start"])

        mock_installer.assert_called_once_with("install", "guardrails-api>=0.2.1")

    def test_skips_install_when_guardrails_api_already_present(self, mocker):
        mock_installer = mocker.patch("guardrails.cli.start.installer_process")
        self._make_start_api_mock(mocker, "0.3.0")

        runner = CliRunner()
        runner.invoke(guardrails, ["start"])

        mock_installer.assert_not_called()

    def test_calls_start_api_without_env_override_for_old_api(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.2.9")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start"])

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(".env", "", 8000)

    def test_calls_start_api_with_env_override_for_new_api(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.3.0")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start"])

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(
            env=".env", config="", port=8000, env_override=False, middleware=""
        )

    def test_passes_env_override_true_to_new_api(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.3.0")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start", "--env-override"])

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(
            env=".env", config="", port=8000, env_override=True, middleware=""
        )

    def test_warns_and_ignores_env_override_for_old_api(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.2.9")
        mock_logger_warning = mocker.patch("guardrails.cli.start.logger.warning")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start", "--env-override"])

        assert result.exit_code == 0
        mock_logger_warning.assert_called_once()
        warning_msg = mock_logger_warning.call_args[0][0]
        assert (
            "'env_override' is only supported for guardrails-api>=0.3.0" in warning_msg
        )
        assert "0.2.9" in warning_msg
        # env_override is NOT passed to the old API
        mock_start_api.assert_called_once_with(".env", "", 8000)

    def test_no_warning_when_env_override_false_with_old_api(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.2.9")
        mock_logger_warning = mocker.patch("guardrails.cli.start.logger.warning")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start"])

        assert result.exit_code == 0
        mock_logger_warning.assert_not_called()
        mock_start_api.assert_called_once_with(".env", "", 8000)

    def test_passes_custom_env_file(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.3.0")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start", "--env", "custom.env"])

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(
            env="custom.env", config="", port=8000, env_override=False, middleware=""
        )

    def test_passes_custom_config(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.3.0")

        runner = CliRunner()
        result = runner.invoke(
            guardrails, ["start", "--config", "guardrails.config.py"]
        )

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(
            env=".env",
            config="guardrails.config.py",
            port=8000,
            env_override=False,
            middleware="",
        )

    def test_passes_custom_port(self, mocker):
        mock_start_api = self._make_start_api_mock(mocker, "0.3.0")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start", "--port", "9000"])

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(
            env=".env", config="", port=9000, env_override=False, middleware=""
        )

    def test_watch_mode_enables_setting(self, mocker):
        from guardrails.settings import settings

        self._make_start_api_mock(mocker, "0.3.0")
        settings._watch_mode_enabled = False

        runner = CliRunner()
        runner.invoke(guardrails, ["start", "--watch"])

        assert settings._watch_mode_enabled is True
        # Cleanup
        settings._watch_mode_enabled = False

    def test_watch_mode_not_set_without_flag(self, mocker):
        from guardrails.settings import settings

        self._make_start_api_mock(mocker, "0.3.0")
        settings._watch_mode_enabled = False

        runner = CliRunner()
        runner.invoke(guardrails, ["start"])

        assert settings._watch_mode_enabled is False

    def test_version_check_major_non_zero_uses_new_signature(self, mocker):
        """A major version != '0' should always use the new API signature."""
        mock_start_api = self._make_start_api_mock(mocker, "1.0.0")

        runner = CliRunner()
        result = runner.invoke(guardrails, ["start", "--env-override"])

        assert result.exit_code == 0
        mock_start_api.assert_called_once_with(
            env=".env", config="", port=8000, env_override=True, middleware=""
        )

    def test_calls_trace_if_enabled(self, mocker):
        self._make_start_api_mock(mocker, "0.3.0")
        mock_trace = mocker.patch("guardrails.cli.start.trace_if_enabled")

        runner = CliRunner()
        runner.invoke(guardrails, ["start"])

        mock_trace.assert_called_once_with("start")

    def test_calls_version_warnings(self, mocker):
        from guardrails.cli.hub.console import console

        self._make_start_api_mock(mocker, "0.3.0")
        mock_version_warnings = mocker.patch(
            "guardrails.cli.start.version_warnings_if_applicable"
        )

        runner = CliRunner()
        runner.invoke(guardrails, ["start"])

        mock_version_warnings.assert_called_once_with(console)

    def test_logs_starting_server_info(self, mocker):
        self._make_start_api_mock(mocker, "0.3.0")
        mock_logger_info = mocker.patch("guardrails.cli.start.logger.info")

        runner = CliRunner()
        runner.invoke(guardrails, ["start"])

        mock_logger_info.assert_any_call("[INFO]: Starting Guardrails server")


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
            "env": ".env",
            "config": "",
            "port": 8000,
            "watch": False,
            "env_override": False,
            "middleware": "",
        }
        defaults.update(kwargs)
        cli_start(**defaults)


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

