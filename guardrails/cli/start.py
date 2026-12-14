import typer
from importlib.metadata import version

from guardrails.cli.guardrails import guardrails
from guardrails.cli.hub.utils import installer_process
from guardrails.cli.logger import logger
from guardrails.cli.telemetry import trace_if_enabled
from guardrails.cli.version import version_warnings_if_applicable
from guardrails.cli.hub.console import console
from guardrails.settings import settings


def api_is_installed() -> bool:
    try:
        import guardrails_api  # type: ignore  # noqa

        return True
    except ImportError:
        return False


@guardrails.command()
def start(
    env: str = typer.Option(
        default=".env",
        help="An env file to load environment variables from.",
    ),
    config: str = typer.Option(
        default="",
        help="A config file to load Guards from.",
    ),
    port: int = typer.Option(
        default=8000,
        help="The port to run the server on.",
    ),
    watch: bool = typer.Option(
        default=False, is_flag=True, help="Enable watch mode for logs."
    ),
    env_override: bool = typer.Option(
        default=False,
        help="Override existing environment variables with values from the env file.",
    ),
    middleware: str = typer.Option(
        default="",
        help="A middleware file to apply.",
    ),
):
    logger.debug("Checking for prerequisites...")
    if not api_is_installed():
        package_name = "guardrails-api>=0.2.1"
        installer_process("install", package_name)

    from guardrails_api.cli.start import start as start_api  # type: ignore

    guardrails_api_version = version("guardrails_api")

    major, minor, *_ = guardrails_api_version.split(".")

    logger.info("[INFO]: Starting Guardrails server")

    if watch:
        settings._watch_mode_enabled = True

    version_warnings_if_applicable(console)
    trace_if_enabled("start")

    if major == "0" and int(minor) < 3:
        if env_override:
            logger.warning(
                "[WARNING]: 'env_override' is only supported for guardrails-api>=0.3.0."
                f"  You have guardrails-api=={guardrails_api_version}."
                "  'env_override' will be ignored."
            )

        start_api(env, config, port)
    else:
        import inspect

        sig = inspect.signature(start_api)
        call_kwargs = {
            "env": env,
            "config": config,
            "port": port,
            "env_override": env_override,
            "middleware": middleware,
        }
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        ):
            defaults = {
                "env": ".env",
                "config": "",
                "port": 8000,
                "env_override": False,
                "middleware": "",
            }
            dropped = [k for k in call_kwargs if k not in sig.parameters]
            for k in dropped:
                if call_kwargs[k] != defaults[k]:
                    if k in ("config", "middleware"):
                        logger.error(
                            f"[ERROR]: '{k}' is not supported by "
                            f"guardrails-api=={guardrails_api_version}. "
                            f"Refusing to start without '{k}'."
                        )
                        raise typer.Exit(code=1)
                    logger.warning(
                        f"[WARNING]: '{k}' is not supported by "
                        f"guardrails-api=={guardrails_api_version}. "
                        f"'{k}' will be ignored."
                    )
            call_kwargs = {
                k: v for k, v in call_kwargs.items() if k in sig.parameters
            }
        start_api(**call_kwargs)  # type: ignore
