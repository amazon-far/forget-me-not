import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from loguru import logger


def save_git_state(log_dir: Path) -> str:
    try:
        repo_dir = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit_hash = os.environ.get("HOLOSOMA_GIT_COMMIT") or os.environ.get("COMMIT") or "unknown"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "diff.patch").write_bytes(b"")
        (log_dir / "git_commit_hash.txt").write_text(commit_hash + "\n")
        logger.warning(f"Not a Git checkout; recorded commit {commit_hash!r} from the environment and an empty diff.patch in {log_dir}")
        return commit_hash
    diff = subprocess.check_output(
        ["git", "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", commit_hash, "--"], cwd=repo_dir
    )
    untracked_files = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=repo_dir)
    for filename in untracked_files.split(b"\0"):
        if not filename or (repo_dir / os.fsdecode(filename)).is_relative_to(log_dir.resolve()):
            continue
        result = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", "--", "/dev/null", os.fsdecode(filename)],
            cwd=repo_dir, stdout=subprocess.PIPE, check=False,
        )
        # Git diff --no-index returns 1 when the new file differs from /dev/null
        if result.returncode not in (0, 1):
            result.check_returncode()
        diff += result.stdout

    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "diff.patch").write_bytes(diff)
    (log_dir / "git_commit_hash.txt").write_text(commit_hash + "\n")
    logger.info(f"Saved Git commit {commit_hash} and diff.patch to {log_dir}")
    return commit_hash


class LoguruLoggingBridge(logging.Handler):
    """Bridge Python's standard logging to loguru.

    This handler redirects all standard logging calls to loguru,
    providing unified logging output.
    """

    def emit(self, record):
        # Get corresponding loguru level
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where the logged message originated
        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


class LoguruStream:
    def write(self, message):
        if message.strip():  # Only log non-empty messages
            logger.info(message.strip())  # Changed to debug level

    def flush(self):
        pass


@contextmanager
def capture_stdout_to_loguru():
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    loguru_stream = LoguruStream()
    old_stdout = sys.stdout
    sys.stdout = loguru_stream
    try:
        yield
    finally:
        sys.stdout = old_stdout
        logger.remove()
        console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
        logger.add(sys.stdout, level=console_log_level, colorize=True)
