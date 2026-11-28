#!/usr/bin/env python3
"""Thin wrapper invoking core calibration (`colesion_ai.calibrate`) for `ui-eval/.env`."""

import logging
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colesion_ai.calibrate import calibrate_from_ui_env


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    calibrate_from_ui_env(Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
