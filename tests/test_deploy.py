from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
WRAPPER_SCRIPT = DEPLOY_DIR / "run-photo-app.sh"
COMPOSE_BASE = REPO_ROOT / "docker-compose.yml"
COMPOSE_OVERRIDE = DEPLOY_DIR / "docker-compose.override.yml"
SYSTEMD_SERVICE = DEPLOY_DIR / "systemd" / "photo-app-publish.service"
SYSTEMD_TIMER = DEPLOY_DIR / "systemd" / "photo-app-publish.timer"

IS_WINDOWS = sys.platform.startswith("win")


class _CaptureServer:
    """Tiny local HTTP server recording heartbeat GET and alert webhook POST requests."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, list[str]], str]] = []
        captured = self.requests

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                captured.append(("GET", parsed.path, parse_qs(parsed.query), ""))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
                parsed = urlparse(self.path)
                captured.append(("POST", parsed.path, parse_qs(parsed.query), body))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    def __enter__(self) -> _CaptureServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _write_stub_docker(path: Path, script_body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\n" + script_body, encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX bash wrapper targets Linux dockerpi host")
def test_wrapper_syntax_and_executable_bit() -> None:
    assert WRAPPER_SCRIPT.is_file()
    assert os.access(WRAPPER_SCRIPT, os.X_OK), "deploy/run-photo-app.sh must be executable"
    res = subprocess.run(
        ["bash", "-n", str(WRAPPER_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX bash wrapper targets Linux dockerpi host")
def test_wrapper_silent_on_success_and_pings_uptime_kuma(tmp_path: Path) -> None:
    stub = _write_stub_docker(
        tmp_path / "fake-docker",
        'echo "Published 215 slide(s) to hermes@192.168.178.56 (semantic_filters=off)"\nexit 0\n',
    )
    log_file = tmp_path / "logs" / "last-run.log"

    with _CaptureServer() as srv:
        env = os.environ.copy()
        env.update(
            {
                "PHOTO_APP_DOCKER_BIN": str(stub),
                "PHOTO_APP_COMPOSE_DIR": str(REPO_ROOT),
                "PHOTO_APP_LOG_FILE": str(log_file),
                "PHOTO_APP_HEARTBEAT_URL": f"{srv.base_url}/api/push/token123",
                "PHOTO_APP_ALERT_WEBHOOK_URL": f"{srv.base_url}/alert",
            }
        )
        res = subprocess.run(
            [str(WRAPPER_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    assert res.returncode == 0
    assert res.stdout == ""
    assert res.stderr == ""
    assert log_file.is_file()
    assert "Published 215 slide(s)" in log_file.read_text(encoding="utf-8")

    # Uptime Kuma push pinged with status=up and numeric ping; failure webhook NOT called
    assert len(srv.requests) == 1
    method, path, query, _ = srv.requests[0]
    assert method == "GET"
    assert path == "/api/push/token123"
    assert query.get("status") == ["up"]
    assert query.get("ping", [""])[0].isdigit()


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX bash wrapper targets Linux dockerpi host")
def test_wrapper_surfaces_failure_with_log_tail_and_alerts(tmp_path: Path) -> None:
    stub = _write_stub_docker(
        tmp_path / "fake-docker",
        (
            'echo "Syncing Nextcloud library..."\n'
            'echo "Error: publish failed: Refusing to publish 0 slide(s) '
            '(below --min-slides 50; previous deck had 215)" >&2\n'
            "exit 1\n"
        ),
    )
    log_file = tmp_path / "logs" / "last-run.log"

    with _CaptureServer() as srv:
        env = os.environ.copy()
        env.update(
            {
                "PHOTO_APP_DOCKER_BIN": str(stub),
                "PHOTO_APP_COMPOSE_DIR": str(REPO_ROOT),
                "PHOTO_APP_LOG_FILE": str(log_file),
                "PHOTO_APP_HEARTBEAT_URL": f"{srv.base_url}/api/push/token123",
                "PHOTO_APP_ALERT_WEBHOOK_URL": f"{srv.base_url}/alert",
            }
        )
        res = subprocess.run(
            [str(WRAPPER_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    assert res.returncode == 1
    assert res.stdout == ""
    assert "[ERROR]" in res.stderr
    assert "exit=1" in res.stderr
    assert "Refusing to publish 0 slide(s)" in res.stderr
    assert log_file.is_file()

    # Both Uptime Kuma (status=down) and webhook alert fired
    methods_and_paths = [(m, p) for m, p, _, _ in srv.requests]
    assert ("GET", "/api/push/token123") in methods_and_paths
    assert ("POST", "/alert") in methods_and_paths

    hb_req = next(r for r in srv.requests if r[1] == "/api/push/token123")
    assert hb_req[2].get("status") == ["down"]
    assert "exit=1" in hb_req[2].get("msg", [""])[0]
    assert hb_req[2].get("ping", [""])[0].isdigit()

    wh_req = next(r for r in srv.requests if r[1] == "/alert")
    assert "Refusing to publish 0 slide(s)" in wh_req[3]


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX bash wrapper targets Linux dockerpi host")
def test_wrapper_autodetects_rootless_docker_socket_and_uses_separate_logs_dir(
    tmp_path: Path,
) -> None:
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    sock_path = runtime_dir / "docker.sock"
    af_unix = getattr(socket, "AF_UNIX", None)
    assert af_unix is not None
    sock = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        sock.bind(str(sock_path))
        compose_dir = tmp_path / "photo-app"
        compose_dir.mkdir()
        (compose_dir / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")

        captured_docker_host = tmp_path / "docker_host.txt"
        stub = _write_stub_docker(
            tmp_path / "fake-docker",
            f'printf "%s" "${{DOCKER_HOST:-}}" > "{captured_docker_host}"\nexit 0\n',
        )

        env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
        env.update(
            {
                "XDG_RUNTIME_DIR": str(runtime_dir),
                "PHOTO_APP_DOCKER_BIN": str(stub),
                "PHOTO_APP_COMPOSE_DIR": str(compose_dir),
            }
        )
        res = subprocess.run(
            [str(WRAPPER_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        sock.close()

    assert res.returncode == 0
    assert captured_docker_host.read_text(encoding="utf-8") == f"unix://{sock_path}"
    # Default log lands in separate host-owned logs/ directory, NOT inside data/
    assert (compose_dir / "logs" / "last-run.log").is_file()
    assert not (compose_dir / "data").exists()


def test_systemd_units_schedule_0315_london_with_random_delay() -> None:
    assert SYSTEMD_SERVICE.is_file()
    assert SYSTEMD_TIMER.is_file()

    service_text = SYSTEMD_SERVICE.read_text(encoding="utf-8")
    timer_text = SYSTEMD_TIMER.read_text(encoding="utf-8")

    assert "Type=oneshot" in service_text
    assert "%h/photo-app/deploy/run-photo-app.sh" in service_text
    assert "network-online.target" not in service_text
    assert "After=docker.service" in service_text
    assert "03:15:00 Europe/London" in timer_text
    assert "RandomizedDelaySec=" in timer_text
    assert "Persistent=true" in timer_text


def test_docker_compose_override_validates_without_hardcoded_secrets(tmp_path: Path) -> None:
    assert COMPOSE_BASE.is_file()
    assert COMPOSE_OVERRIDE.is_file()

    override_text = COMPOSE_OVERRIDE.read_text(encoding="utf-8")
    assert "NEXTCLOUD_PHOTO_APP_PASSWORD=" not in override_text
    assert "ghp_" not in override_text
    assert "github_pat_" not in override_text
    assert "--remote-target" in override_text
    assert "--verify-url" in override_text
    assert "/home/photoapp/.ssh/id_ed25519" in override_text
    assert "/home/photoapp/.ssh/known_hosts" in override_text

    docker_bin = shutil.which("docker")
    if docker_bin is None:
        pytest.skip("docker CLI not installed in test environment")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NEXTCLOUD_PHOTO_URL=https://nc.example.test/remote.php/dav/files/kiosk/Photos/",
                "NEXTCLOUD_PHOTO_USER=kiosk",
                "NEXTCLOUD_PHOTO_APP_PASSWORD=dummy-test-password",
                "PHOTO_APP_DATA_DIR=./data",
                "PHOTO_APP_SSH_KEY=./secrets/id_ed25519",
                "PHOTO_APP_KNOWN_HOSTS=./secrets/known_hosts",
                "PI_REMOTE_TARGET=hermes@192.168.178.56:~/.local/share/kitchen-display/photos",
                "PI_VERIFY_URL=http://192.168.178.56:8788/photos/manifest.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            docker_bin,
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(COMPOSE_BASE),
            "-f",
            str(COMPOSE_OVERRIDE),
            "config",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert str(REPO_ROOT / "data") in res.stdout
    assert "hermes@192.168.178.56:~/.local/share/kitchen-display/photos" in res.stdout
    assert "http://192.168.178.56:8788/photos/manifest.json" in res.stdout
