"""Run everything on this machine without Docker:  uv run python -m scripts.dev"""

import argparse
import os
import secrets
from pathlib import Path

import uvicorn
from dotenv import dotenv_values

from gateway.app import create_app
from gateway.config import Settings
from scripts.local_services import LocalServices

ROOT = Path(__file__).resolve().parent.parent


def admin_key(data: Path) -> str:
    """ADMIN_KEY from the environment or .env, else a random one kept in .data/admin_key."""
    configured = os.environ.get("ADMIN_KEY") or dotenv_values(ROOT / ".env").get("ADMIN_KEY")
    if configured:
        return configured
    path = data / "admin_key"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(24))
        path.chmod(0o600)
    return path.read_text().strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--data", type=Path, default=ROOT / ".data")
    args = parser.parse_args()
    os.chdir(ROOT)
    services = LocalServices(args.data)
    database_url, redis_url = services.start()
    try:
        key = admin_key(args.data)
        settings = Settings(admin_key=key, database_url=database_url, redis_url=redis_url, qdrant_url=":memory:")
        print(f"\n  Dashboard:  http://localhost:{args.port}/dashboard\n  Admin key:  {key}\n", flush=True)
        uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        services.stop()


if __name__ == "__main__":
    main()
