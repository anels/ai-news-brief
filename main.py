import logging
import sys
import os
import time

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from log_config import setup_logging
setup_logging(log_name='scheduler')

from pipeline_runner import run_pipeline, cleanup_old_articles
from config_loader import ConfigLoader
def run_all_jobs():
    """Wrapper to run all scheduled jobs."""
    
    run_pipeline()
    cleanup_old_articles()


def run_all_jobs_in_subprocess():
    """Runs run_all_jobs once in a child process, which exits when done, releasing its whole 2G+ of memory.
    The parent process (Scheduler) stays resident in its loop, keeping its memory footprint small.

    Key protections:
    - The child's stdin/stdout/stderr are all detached to DEVNULL, so sharing the console with the
      parent cannot interfere either way (Windows QuickEdit, console-handle oddities, etc., no longer touch the parent).
    - On Windows, CREATE_NEW_PROCESS_GROUP gives the child its own process group, so Ctrl+C /
      CTRL_CLOSE_EVENT reaching the parent console does not propagate straight into the child.
    - The child's logs already go through FileHandler to logs/scheduler_*.log, so dropping stdout
      costs nothing in troubleshooting.
    """
    import subprocess
    import sys
    import threading
    logging.info("Spawning child process to execute jobs and release memory...")
    popen_kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "bufsize": 1,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        # Forces child Python processes to UTF-8 with line-buffered stdout, so logs stream through to the parent console in real time.
        child_env = os.environ.copy()
        child_env.setdefault("PYTHONIOENCODING", "utf-8")
        child_env["PYTHONUNBUFFERED"] = "1"
        popen_kwargs["env"] = child_env

    proc = subprocess.Popen([sys.executable, "-u", __file__, "--child-job"], **popen_kwargs)

    def _pump(stream):
        try:
            for line in iter(stream.readline, ""):
                if not line:
                    break
                sys.stdout.write(line)
                sys.stdout.flush()
        finally:
            try:
                stream.close()
            except Exception:
                pass

    t = threading.Thread(target=_pump, args=(proc.stdout,), daemon=True)
    t.start()
    rc = proc.wait()
    t.join(timeout=5)
    logging.info(f"Child process finished (exit={rc}). Memory released.")

if __name__ == "__main__":
    # ─────────────────────────────────────────────────────────────
    # How to use: run `python main.py` directly from the command line.
    # The parent process stays resident and triggers the job on schedule.interval_hours from config.yaml.
    # To stop, Ctrl+C.
    #
    # `--child-job` is the switch the parent uses when spawning a child; never pass it by hand.
    # ─────────────────────────────────────────────────────────────
    if len(sys.argv) > 1 and sys.argv[1] == "--child-job":
        # Child-process branch: force-exit after one run so Playwright / thread pools and other leftovers cannot leave a zombie process.
        run_all_jobs()
        os._exit(0)
    else:
        # Parent-process branch: a resident loop scheduler, spawning one child per round to run the job.
        from scheduler import Scheduler
        config = ConfigLoader.get_instance().get('schedule')
        run_interval = config.get('interval_hours')

        logging.info(
            f"InBrief scheduler starting. Interval = {run_interval}h "
            f"(randomized). Ctrl+C to stop."
        )
        scheduler = Scheduler(interval_hours=run_interval, job_func=run_all_jobs_in_subprocess)
        # Top-level catch-all: apart from Ctrl+C / SystemExit, every exception is recorded so the diagnosis survives the process staying alive.
        # That way, even if the parent is hit by an occasional OSError / console exception, the log shows the reason
        # instead of it vanishing without a sound.
        try:
            scheduler.start()
        except KeyboardInterrupt:
            logging.info("Scheduler stopped by user (Ctrl+C).")
        except SystemExit:
            raise
        except BaseException:
            logging.exception("Scheduler crashed with an unexpected exception.")
            raise
