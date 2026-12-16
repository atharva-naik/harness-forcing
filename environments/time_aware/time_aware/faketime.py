"""Keep the agent's system clock in step with the simulated clock.

The rollout image ships libfaketime and /opt/ta/faketime_env.sh. Bash sources that script
through BASH_ENV, which is set only for the agent's bash commands (harness env) and the
job runner (toolset env). It preloads libfaketime and points it at
<workspace>/.vf-time/faketimerc, re-read on every time call (FAKETIME_NO_CACHE=1). The
harness's own process never sources it, so it keeps real time. This module writes that
file: simulated "now" = the rollout's real start time + simulated seconds used, in
libfaketime's absolute format ("@YYYY-MM-DD HH:MM:SS", UTC). Writes are atomic
(temp file + rename), because libfaketime may read the file at any moment.
"""

from __future__ import annotations

import os
import time

BASH_ENV = "/opt/ta/faketime_env.sh"
REL_PATH = ".vf-time/faketimerc"


def spec(epoch: float, used_s: float) -> str:
    return "@" + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(epoch + max(0.0, used_s))) + "\n"


def write_host(host_workspace: str, epoch: float, used_s: float) -> bool:
    """Atomically write the clock file into the workspace from the host side."""
    if not host_workspace or not epoch:
        return False
    try:
        d = os.path.join(host_workspace, os.path.dirname(REL_PATH))
        os.makedirs(d, exist_ok=True)
        path = os.path.join(host_workspace, REL_PATH)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(spec(epoch, used_s))
        os.replace(tmp, path)
        return True
    except OSError:
        return False
