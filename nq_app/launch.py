"""Start the local API and dashboard together; stop both on exit."""

import argparse
import signal
import subprocess
import sys

from nq_app import ROOT
from nq_app.process import running_api


def main():
    """Use a private API port and expose only the dashboard on the requested host."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8061)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with running_api() as api_url:
        command = [
            sys.executable,
            "-m",
            "nq_app.dashboard",
            "--api-url",
            api_url,
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        child = subprocess.Popen(command, cwd=ROOT)
        try:
            print(f"Open http://{args.host}:{args.port}", flush=True)
            raise SystemExit(child.wait())
        except KeyboardInterrupt:
            pass
        finally:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
