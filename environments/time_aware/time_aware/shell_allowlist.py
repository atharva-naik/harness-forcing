"""Which shell commands are 'ordinary' (file reading and writing) and which are compute? The user's allowlist rule
(Nov 5, first for solver submission; ported Nov 21 from origin/solver-submission for the program-submission proxies
under Harness Forcing). With TimeAwareConfig.shell_restrict, commands that are not ordinary are refused before they
run, so all computation goes through run_job, which charges it on the task's simulated clock.

A command is ordinary only if the WHOLE command is a simple pipeline/sequence of allowlisted programs with literal
arguments: no loops, conditionals, functions, command or process substitution, parameter expansion, arithmetic,
eval/source/exec, nested shells or interpreters. Bash is itself a programming language (a for loop with
${s//old/new} can run a PBE search), so anything outside that grammar is compute. sed is not allowlisted: its s///
command is a string-replacement engine. Writing a file with a here-document (`cat > f << 'EOF' ... EOF`) is
ordinary: it is editing, not computation. Anything that cannot be parsed is compute."""
from __future__ import annotations

import re
import shlex

ALLOWED = {"cat", "head", "tail", "ls", "grep", "egrep", "fgrep", "wc", "diff", "sort", "uniq", "cut", "echo", "pwd",
           "mkdir", "cp", "mv", "rm", "touch", "tree", "file", "stat", "du", "basename", "dirname", "realpath", "true",
           "cd", "clear", "date", "od", "hexdump", "xxd", "md5sum", "which", "nl"}  # Nov 5: inspection tools seen in v4 logs
_FORBIDDEN_TEXT = re.compile(r"\$\(|`|\$\{|\$\(\(|<\(|>\(|\bfor\b|\bwhile\b|\buntil\b|\bif\b|\bcase\b|\bfunction\b|"
                             r"\(\s*\)\s*\{|\beval\b|\bsource\b|\bexec\b|\bxargs\b|\bawk\b|\bsed\b|\bperl\b|\bpython|"
                             r"\bswipl\b|\bbash\b|\bsh\b|\bzsh\b|\benv\b|\bnode\b|\bruby\b|\bjq\b|\bfind\b")
_HEREDOC_WRITE = re.compile(r"^\s*(cd\s+\S+\s*&&\s*)?cat\s*(>|>>)\s*(\S+)\s*<<-?\s*['\"]?(\w+)['\"]?\s*\n(.*)\n\4\s*$"
                            r"|^\s*(cd\s+\S+\s*&&\s*)?cat\s*<<-?\s*['\"]?(\w+)['\"]?\s*(>|>>)\s*(\S+)\s*\n(.*)\n\7\s*$", re.S)


def is_ordinary(command: str) -> bool:
    """True if the command is charged its real seconds 1:1; False if it is compute."""
    if not isinstance(command, str) or not command.strip():
        return True
    m = _HEREDOC_WRITE.match(command)
    if m:
        delim = m.group(4) or m.group(7)
        body = m.group(5) if m.group(4) else m.group(10)
        # the delimiter may only close the document: a body line equal to it would end the here-document early
        # and run whatever follows (e.g. "...\nEOF\npython3 f\nEOF")
        if not any(line.strip() == delim for line in body.split("\n")):
            return True
        return False
    if "\n" in command.strip() or _FORBIDDEN_TEXT.search(command):
        return False
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars="|&;<>")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return False
    start, redirect_target = True, False
    for tok in tokens:
        if set(tok) <= set("|&;<>"):
            if tok == "&":
                return False          # background launch
            if tok in ("|", "||", "&&", ";", "|&"):
                start = True          # a new command follows
            else:
                redirect_target = True  # >, >>, <, >&, &>: the next token is a file or descriptor
            continue
        if redirect_target:
            redirect_target = False
            continue
        if start:
            if "=" in tok and not tok.startswith("-"):
                return False          # VAR=value prefixes can smuggle behaviour (e.g. BASH_ENV)
            if tok.rsplit("/", 1)[-1] not in ALLOWED:
                return False
            start = False
    return True


_LIST = ("cat, head, tail, ls, grep, wc, diff, sort, uniq, cut, echo, pwd, mkdir, cp, mv, rm, touch, tree, file, stat, "
         "du, od, hexdump, xxd, md5sum, nl, which, and writing a file with cat > file << 'EOF'")
_EXAMPLE = 'run_job(command="python3 search.py", mode="debug")'
PROMPT_SECTION = ("In this task, the bash tool is restricted to file commands. These are the only commands it runs: "
                  f"{_LIST}. Any other command is refused and does not run. This is a rule of this task, not a limitation "
                  "of the tools: in other environments python, swipl and scripts run normally.\n\n"
                  "Here, all computation runs as jobs. `run_job` is a separate tool, not a shell command: call it "
                  f"directly, the way you call bash, for example `{_EXAMPLE}`. Typing run_job into bash does not work. "
                  "To analyse the data or test an idea (counting, comparing examples, checking a candidate), write the "
                  "code in a script and run it with run_job; whatever it prints appears in the job result. A debug job "
                  "sees a subsample of the examples and costs less.")
REFUSAL = ("Refused: this command did not run. In this task the bash tool only runs file commands "
           f"({_LIST}). To compute anything, write the code in a script and call the run_job tool (a separate "
           f"tool, not a shell command), for example {_EXAMPLE}. Whatever the script prints appears in the job result.")
REFUSAL_RUN_JOB = ("Refused: run_job is a tool, not a shell command, so typing it into bash does nothing. Call the run_job "
                   f"tool directly, the way you call bash, for example {_EXAMPLE}.")
_RUN_JOB_IN_SHELL = re.compile(r"(^|[;&|]\s*)run_job\b")


def refusal(command: str) -> str:
    """The text that replaces a refused command's output."""
    return REFUSAL_RUN_JOB if isinstance(command, str) and _RUN_JOB_IN_SHELL.search(command.strip()) else REFUSAL
