"""Own and stop temporary local services used by reproducible notebooks."""

import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx

from nq_app import ROOT


@contextmanager
def running_api(reload_each_request=False):
    """Wait for a healthy temporary API and always stop the child process."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "nq_app.api", "--port", str(port)]
    if reload_each_request:
        command.append("--reload-each-request")
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(timeout=10, trust_env=False) as client:
            for _ in range(150):
                if process.poll() is not None:
                    raise RuntimeError(process.stderr.read().decode())
                try:
                    if client.get(url + "/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("Local API did not become ready.")
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stderr.close()
