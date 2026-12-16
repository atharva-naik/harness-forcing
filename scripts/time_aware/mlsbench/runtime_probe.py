"""Start the verifiers Apptainer runtime on an image and prepare the bash harness's program in it,
printing every step's output (a harness-setup failure shows only uv's last stderr line).

    python scripts/time_aware/mlsbench/runtime_probe.py <image> [workdir]
"""
import asyncio, sys

from verifiers.v1.harnesses.bash.harness import CHAT_PROGRAM_SOURCE
from verifiers.v1.runtimes.apptainer import ApptainerConfig, ApptainerRuntime


async def main(image: str, workdir: str) -> None:
    rt = ApptainerRuntime(ApptainerConfig(image=image, workdir=workdir))
    await rt.start()
    try:
        for cmd in ('id; echo HOME=$HOME TMPDIR=$TMPDIR; env | sort | grep -iE "uv|cache|xdg|home|path"; '
                    'ls -ld $HOME /tmp /tmp/vf-scripts 2>&1; df -h /tmp $HOME 2>&1 | tail -2',):
            r = await rt.run(["sh", "-c", cmd], {})
            print(f"$ {cmd}\n[{r.exit_code}]\n{r.stdout}\n{r.stderr}")
        try:
            print(await rt.prepare_uv_script(CHAT_PROGRAM_SOURCE, {}))
        except Exception as e:  # noqa: BLE001
            print("prepare failed:", e)
            r = await rt.run(["sh", "-c", 'export PATH="$HOME/.local/bin:$PATH"; command -v uv; ls /tmp/vf-scripts; '
                              'uv sync --script /tmp/vf-scripts/*.py -v --no-config 2>&1 | tail -30'], {"UV_OFFLINE": "false"})
            print(r.stdout, r.stderr)
    finally:
        await rt.stop()


asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "/workspace"))
