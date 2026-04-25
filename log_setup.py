import logging
import os
from datetime import datetime
from pathlib import Path

# Always write logs to <project_root>/all_logs/ regardless of CWD
_LOG_DIR = Path(__file__).resolve().parent / "all_logs"


class _DailyFileHandler(logging.Handler):
    """
    File handler that opens a new dated log file at midnight automatically.

    Avoids the standard FileHandler problem where the server is started on
    Day-1 and continues writing to Day-1's log file on Day-2 and beyond.
    Each emit() checks the current date and opens a new file if needed.
    """

    def __init__(self, log_dir: Path):
        super().__init__()
        self.log_dir = log_dir
        self._current_date: str = ""
        self._fh: logging.FileHandler | None = None

    def _rotate_if_needed(self):
        today = datetime.now().strftime("%d-%m-%Y")
        if today != self._current_date:
            if self._fh:
                self._fh.close()
            self._fh = logging.FileHandler(
                self.log_dir / f"{today}.log", encoding="utf-8"
            )
            if self.formatter:
                self._fh.setFormatter(self.formatter)
            self._current_date = today

    def setFormatter(self, fmt):
        super().setFormatter(fmt)
        if self._fh:
            self._fh.setFormatter(fmt)

    def emit(self, record):
        try:
            self._rotate_if_needed()
            self._fh.emit(record)
        except Exception:
            self.handleError(record)

    def close(self):
        if self._fh:
            self._fh.close()
        super().close()


def setup_logger(module_name: str) -> logging.Logger:
    logger = logging.getLogger(module_name)
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        _LOG_DIR.mkdir(exist_ok=True)

        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        # File handler — rotates to a new file at midnight automatically
        file_handler = _DailyFileHandler(_LOG_DIR)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Console handler — so logs also appear in uvicorn terminal output
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
