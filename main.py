"""Entry point. Network starts ONLY when executed explicitly:
    .venv/bin/python main.py --once   # single cycle
    .venv/bin/python main.py --loop   # continuous
Live trading is impossible in Stage 0/1 (no execution code exists).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="LBANK_AI_BOT Stage 0/1 collector")
    parser.add_argument("--once", action="store_true", help="run a single cycle")
    parser.add_argument("--loop", action="store_true", help="run continuously")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    if not (args.once or args.loop):
        parser.print_help()
        return 0

    from config.settings import get_settings
    from data.collector import build_collector

    settings = get_settings()
    settings.assert_safe_mode()

    async def _run() -> int:
        collector = await build_collector(settings)
        try:
            if args.once:
                await collector.refresh_symbols()
                stats = await collector.run_once()
                print(stats, f"mode={collector.mode}")
            else:
                await collector.run_forever()  # refreshes symbols itself
        finally:
            collector.close()
            await collector.lbank.aclose()
            for src in collector.ext_sources.values():
                await src.aclose()  # type: ignore[attr-defined]
        return 0

    try:
        return asyncio.run(_run())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
