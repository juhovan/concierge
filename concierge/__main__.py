"""Entry point: `python -m concierge --config /app/config.yml`."""

from __future__ import annotations

import argparse
import logging

from aiohttp import web

from .app import create_app
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="concierge: OpenAI-compatible LLM front door")
    parser.add_argument("--config", required=True, help="path to config.yml")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config)
    web.run_app(create_app(config), host=config.listen, port=config.port, print=None)


if __name__ == "__main__":
    main()
