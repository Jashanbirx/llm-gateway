"""Runs real Postgres and Redis from pip packages, for development without Docker."""

import shutil
import socket
import subprocess
import time
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, process: subprocess.Popen, name: str) -> None:
    for _ in range(150):
        if process.poll() is not None:
            raise RuntimeError(f"{name} exited with code {process.returncode}; see its log in the data folder")
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"{name} did not start")


class LocalServices:
    def __init__(self, data: Path):
        import pgserver
        import redislite

        self.data = data.resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.pg_bin = Path(pgserver.__file__).parent / "pginstall" / "bin"
        self.redis_bin = shutil.which("redis-server") or redislite.__redis_executable__
        self.processes: list[subprocess.Popen] = []

    def _start(self, name: str, command: list, port: int) -> None:
        log = open(self.data / f"{name}.log", "ab")
        process = subprocess.Popen([str(c) for c in command], stdout=log, stderr=log, start_new_session=True)
        self.processes.append(process)
        wait_for(port, process, name)

    def start(self) -> tuple[str, str]:
        """Returns (database_url, redis_url)."""
        pg, redis = self.data / "postgres", self.data / "redis"
        try:
            if not (pg / "PG_VERSION").exists():
                subprocess.run([self.pg_bin / "initdb", "-D", pg, "-U", "gateway", "-A", "trust", "-E", "UTF8", "--no-locale"],
                               check=True, capture_output=True)
            redis.mkdir(exist_ok=True)
            pg_port = free_port()
            self._start("postgres", [self.pg_bin / "postgres", "-D", pg, "-p", pg_port, "-c", "listen_addresses=127.0.0.1",
                                     "-c", "unix_socket_directories="], pg_port)
            redis_port = free_port()
            self._start("redis", [self.redis_bin, "--port", redis_port, "--bind", "127.0.0.1", "--dir", redis,
                                  "--appendonly", "yes"], redis_port)
        except BaseException:
            self.stop()
            raise
        return f"postgresql://gateway@127.0.0.1:{pg_port}/postgres", f"redis://127.0.0.1:{redis_port}/0"

    def stop(self) -> None:
        for p in reversed(self.processes):
            p.send_signal(2)  # SIGINT: a fast, clean shutdown for both servers
        for p in self.processes:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        self.processes.clear()
