"""Start and find local dashboards using their configured data locations."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from errno import EADDRINUSE
import fcntl
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
from shutil import which
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.parse import urlsplit

from radio_diffusion.paths import REPOSITORY_ROOT, get_path, load_env


_HOST = "127.0.0.1"


@dataclass(frozen=True)
class RunningDashboard:
    """The process and port recorded for a dashboard we started."""

    pid: int
    port: int
    process_started: str

    @property
    def uri(self) -> str:
        return f"http://{_HOST}:{self.port}"


def _process_start(pid: int) -> str | None:
    """Check that a recorded PID still refers to the same live Linux process."""
    if pid <= 0:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == "Z" else fields[19]


def _choose_port(preferred_port: int) -> int:
    """Use the preferred port when free, or let the OS choose another."""
    with socket.socket() as listener:
        try:
            listener.bind((_HOST, preferred_port))
        except OSError as error:
            if error.errno != EADDRINUSE:
                raise
            listener.bind((_HOST, 0))
        return listener.getsockname()[1]


def _http_ready(port: int, health_path: str) -> bool:
    connection = HTTPConnection(_HOST, port, timeout=1)
    try:
        connection.request("GET", health_path)
        return connection.getresponse().status == 200
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def _dashboard_command(program: str) -> str:
    executable = Path(sys.executable).with_name(program)
    command = str(executable) if executable.is_file() else which(program)
    if command is not None:
        return command
    extra = " -e '.[tracking]'" if program == "mlflow" else " -e ."
    raise FileNotFoundError(f"{program} is unavailable in this environment. Run: python -m pip install{extra}")


def _mlflow_command(data_dir: Path, port: int) -> list[str]:
    artifacts = data_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    return [
        _dashboard_command("mlflow"), "server", "--host", _HOST, "--port", str(port),
        "--workers", "1", "--backend-store-uri", f"sqlite:///{data_dir / 'mlflow.db'}",
        "--serve-artifacts", "--default-artifact-root", "mlflow-artifacts:/",
        "--artifacts-destination", str(artifacts),
    ]


@dataclass(frozen=True)
class DashboardService:
    """One dashboard bound to a specific MLflow database or Optuna journal."""

    name: str
    state_path: Path
    default_port: int
    health_path: str
    command: Callable[[int], list[str]]

    @property
    def log_path(self) -> Path:
        return self.state_path.with_suffix(".log")

    def _read_running(self) -> RunningDashboard | None:
        if not self.state_path.is_file():
            return None
        server = RunningDashboard(**json.loads(self.state_path.read_text(encoding="utf-8")))
        if _process_start(server.pid) == server.process_started:
            return server
        return None

    def status(self) -> RunningDashboard | None:
        """Print the managed server address and SSH command, or report it stopped."""
        server = self._read_running()
        if server is None:
            print(f"{self.name} is stopped.", flush=True)
        elif _http_ready(server.port, self.health_path):
            self._print_access(server)
        else:
            print(f"{self.name} is running but unresponsive. See {self.log_path}.", flush=True)
        return server

    def start(self, port: int | None = None, *, announce: bool = True) -> RunningDashboard:
        """Reuse a healthy server for this storage, or launch one in the background."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            server = self._read_running()
            if server is None:
                server = self._launch(port if port is not None else self.default_port)
            elif not _http_ready(server.port, self.health_path):
                raise RuntimeError(f"{self.name} is unresponsive. See {self.log_path}.")
        if announce:
            self._print_access(server)
        return server

    def _launch(self, preferred_port: int) -> RunningDashboard:
        port = _choose_port(preferred_port)
        with self.log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                self.command(port), cwd=self.state_path.parent, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
        try:
            deadline = monotonic() + 45
            while process.poll() is None and monotonic() < deadline:
                if _http_ready(port, self.health_path):
                    started = _process_start(process.pid)
                    if started is not None:
                        server = RunningDashboard(process.pid, port, started)
                        temporary_path = self.state_path.with_suffix(".json.tmp")
                        temporary_path.write_text(json.dumps(asdict(server)), encoding="utf-8")
                        temporary_path.replace(self.state_path)
                        return server
                sleep(0.2)
            raise RuntimeError(f"{self.name} failed to start. See {self.log_path}.")
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            raise

    def stop(self) -> None:
        """Stop the recorded dashboard process without changing its saved data."""
        if not self.state_path.is_file():
            print(f"{self.name} is stopped.", flush=True)
            return
        with self.state_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            server = self._read_running()
            if server is not None:
                os.killpg(server.pid, signal.SIGTERM)
                deadline = monotonic() + 10
                while _process_start(server.pid) == server.process_started and monotonic() < deadline:
                    sleep(0.1)
                if _process_start(server.pid) == server.process_started:
                    raise RuntimeError(f"{self.name} is still stopping. See {self.log_path}.")
            self.state_path.unlink(missing_ok=True)
        print(f"{self.name} is stopped.", flush=True)

    def _print_access(self, server: RunningDashboard) -> None:
        print(
            f"{self.name}: {server.uri}\n"
            f"SSH forwarding: ssh -N -L {server.port}:{_HOST}:{server.port} <ssh-host>",
            flush=True,
        )


def mlflow_service(data_dir: Path | None = None) -> DashboardService:
    """Use the project's existing MLflow database and artifact directory by default."""
    load_env()
    if data_dir is None:
        data_dir = get_path("MLFLOW_DATA_DIR") if os.environ.get("MLFLOW_DATA_DIR") else REPOSITORY_ROOT / "outputs/mlflow"
    data_dir = data_dir.expanduser().resolve()
    return DashboardService("MLflow", data_dir / "server.json", 5000, "/health", lambda port: _mlflow_command(data_dir, port))


def optuna_dashboard_service(journal: Path) -> DashboardService:
    """Bind the dashboard to this specific Optuna journal."""
    journal = journal.expanduser().resolve()
    return DashboardService(
        "Optuna Dashboard", journal.with_name(journal.name + ".dashboard.json"), 8080, "/api/studies",
        lambda port: [_dashboard_command("optuna-dashboard"), str(journal), "--host", _HOST, "--port", str(port)],
    )


def ensure_mlflow_tracking_uri() -> str:
    """Use an explicitly configured server, or start the project's local server."""
    load_env()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return mlflow_service().start().uri
    endpoint = urlsplit(tracking_uri)
    if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
        raise ValueError("MLFLOW_TRACKING_URI must be an HTTP(S) tracking server URL.")
    return tracking_uri


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("mlflow", "optuna"))
    parser.add_argument("--port", type=int, help="Preferred local port.")
    parser.add_argument("--data-dir", type=Path, help="Persistent MLflow database and artifacts directory.")
    parser.add_argument("--journal", type=Path, help="Optuna journal to display.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help="Show the running dashboard and SSH command.")
    action.add_argument("--stop", action="store_true", help="Stop the managed dashboard.")
    args = parser.parse_args(argv)
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be an integer from 1 to 65535.")
    if args.service == "mlflow" and args.journal is not None:
        parser.error("--journal is only for Optuna Dashboard.")
    if args.service == "optuna" and args.data_dir is not None:
        parser.error("--data-dir is only for MLflow.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.service == "mlflow":
        service = mlflow_service(args.data_dir)
    else:
        journal = args.journal or get_path("OUTPUT_ROOT") / "optuna" / "optuna.journal"
        service = optuna_dashboard_service(journal)
    try:
        if args.status:
            service.status()
        elif args.stop:
            service.stop()
        else:
            service.start(args.port)
    except (OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
