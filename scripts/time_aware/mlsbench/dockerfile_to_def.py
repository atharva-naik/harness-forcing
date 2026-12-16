"""Turn an MLS-Bench task's Dockerfile into an Apptainer definition that replays it step by step.

Six Lite bundles (ts-exogenous-forecast, ts-imputation, llm-rl-importance-sampling,
ai4sci-pla-binding-affinity, llm-ptq-algorithm, quant-concept-drift) do not run from the published
per-package image alone: their Dockerfiles copy in the agent-start workspace, download data, cut
the scored test rows out (they come back only at verification), and check that nothing withheld is
left. We do not port those steps by hand. Every instruction is replayed in order in %post: FROM
becomes the bootstrap image (digest kept), ENV is exported for later steps and written to
%environment, COPY copies from the bundle's environment/ directory (staged into the image by %files
and removed at the end of %post; a bind needs a mount point the image lacks), WORKDIR changes
directory, and RUN runs its command unchanged under `set -e`, so a failing step (including the
bundles' own withholding checks) fails the build.

    python dockerfile_to_def.py <bundle_dir> > task.def
    apptainer build --sandbox <image_dir> task.def
"""
from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path


def instructions(dockerfile: str) -> list[tuple[str, str]]:
    """(keyword, argument) per instruction, with line continuations joined and comments dropped."""
    out, buf = [], ""
    for line in dockerfile.splitlines():
        if not buf and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if line.rstrip().endswith("\\"):
            buf += line.rstrip() + "\n"   # keep the continuation: RUN commands rely on it
            continue
        buf += line
        kw, _, arg = buf.strip().partition(" ")
        out.append((kw.upper(), arg.strip()))
        buf = ""
    if buf.strip():
        kw, _, arg = buf.strip().partition(" ")
        out.append((kw.upper(), arg.strip()))
    return out


def env_pairs(arg: str) -> list[tuple[str, str]]:
    """`ENV K=V K2="V 2"` or the legacy `ENV K V` form."""
    arg = arg.replace("\\\n", " ")   # ENV continuation lines
    if "=" not in arg.split()[0]:
        k, _, v = arg.partition(" ")
        return [(k, v.strip())]
    return [tuple(tok.split("=", 1)) for tok in shlex.split(arg.replace("\n", " "), posix=False)]


STAGE = "/opt/mlsb_bundle_stage"   # the bundle's environment/ inside the image during %post


def to_def(bundle: Path) -> str:
    steps = instructions((bundle / "environment" / "Dockerfile").read_text())
    if not steps or steps[0][0] != "FROM":
        raise ValueError("expected the Dockerfile to start with FROM")
    image = steps[0][1].split()[0]
    post = ["set -e", "export DEBIAN_FRONTEND=noninteractive"]
    env_lines = []
    for kw, arg in steps[1:]:
        if kw == "ENV":
            for k, v in env_pairs(arg):
                post.append(f"export {k}={v}")
                env_lines.append(f"export {k}={v}")
        elif kw == "RUN":
            post.append(arg)
        elif kw == "COPY":
            parts = shlex.split(arg)
            if any(p.startswith("--") for p in parts):
                raise ValueError(f"COPY flags are not supported: {arg}")
            *srcs, dst = parts
            for src in srcs:
                s = f"{STAGE}/" + src.rstrip("/")
                if dst.endswith("/"):
                    post.append(f"mkdir -p {shlex.quote(dst)}")
                    # a directory source copies its contents (Docker semantics); a file copies into dst/
                    post.append(f"if [ -d {s} ]; then cp -a {s}/. {shlex.quote(dst)}; else cp -a {s} {shlex.quote(dst)}; fi")
                else:
                    post.append(f"mkdir -p $(dirname {shlex.quote(dst)})")
                    post.append(f"if [ -d {s} ]; then mkdir -p {shlex.quote(dst)} && cp -a {s}/. {shlex.quote(dst)}; else cp -a {s} {shlex.quote(dst)}; fi")
        elif kw == "WORKDIR":
            post.append(f"mkdir -p {shlex.quote(arg)} && cd {shlex.quote(arg)}")
        elif kw in ("LABEL", "EXPOSE", "CMD", "ENTRYPOINT", "USER", "SHELL", "ARG", "VOLUME", "HEALTHCHECK"):
            if kw in ("USER", "SHELL", "ARG"):
                raise ValueError(f"{kw} is not supported: {arg}")
        else:
            raise ValueError(f"unknown Dockerfile instruction {kw}")
    post.append(f"rm -rf {STAGE}")
    body = ["Bootstrap: docker", f"From: {image}", "", "%files",
            f"    {(bundle / 'environment').resolve()} {STAGE}", "", "%post"]
    body += ["    " + line.replace("\n", "\n    ") for line in post]
    body += ["", "%environment"] + ["    " + l for l in env_lines]
    return "\n".join(body) + "\n"


if __name__ == "__main__":
    sys.stdout.write(to_def(Path(sys.argv[1])))
