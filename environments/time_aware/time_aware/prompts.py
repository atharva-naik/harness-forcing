"""Task prompts, laid out like MLS-Bench instructions so training and transfer prompts match.

MLS-Bench (harbor/tasks-*/<task>/instruction.md) uses: a `# MLS-Bench: <id>` header, a
title, then Objective / Background / Your Workspace / Files You May Edit / ... / Tips /
Time Budget. Proxy prompts follow the same skeleton, and `TIME_BUDGET` is the one block
about time and the time tools. The MLS-Bench adapter substitutes it for MLS-Bench's own
"## Time Budget" section, so every prompt describes time and tools in the same words.
There is no task-specific system prompt; the harness's own system prompt is shared.
"""

from __future__ import annotations

from time_aware import clock as ck

WORKDIR = "/workspace"

TIME_BUDGET = """## Time Budget

You have **{budget}** before submission, covering everything you do here: reading files, \
{thinking}writing code, shell commands, and above all the experiments you run. {price}

Four tools manage time. They are tool calls, not shell commands:
- `run_job(command, mode{forecast_args})` runs `command` as an experiment in `{workdir}` and reports its \
output, how long it took, and how much time is left. `mode="full"` uses all the data you \
can see; `mode="debug"` is a cheaper, noisier check on a subsample.{forecast_rule}
- `clock()` shows how much time you have used and how much is left.
- `forecast(job, low_minutes, high_minutes)` records how long you expect a job to take. \
Use it before jobs whose duration you are unsure of.
- `submit(path)` submits your solution file and ends the session.

Heavy computation in the plain shell is charged at the same rate as jobs, so run \
experiments with `run_job`. If time runs out before you submit, the best candidate you \
evaluated is submitted for you."""

PRICE_ZERO = "Time you do not use is worth nothing, so use it to make your solution as good as you can."
PRICE_LAM = ("Time also has a price here: your final score is reduced by {lam:g} times the "
             "fraction of the budget you used, so stop once further work is not worth its time.")


FORECAST_RULE = (" Every job needs `low_minutes` and `high_minutes`: a range you are 80% sure "
                 "contains how long the job will take. Your ranges are graded: narrow ranges "
                 "that contain the actual duration score best.")


FORECAST_EXP_RULE = (" Every job needs `low_exp` and `high_exp`, integers from 0 to 8: your "
                     "forecast that the job takes between 2^low_exp and 2^high_exp minutes (0 = 1 min, "
                     "3 = 8 min, 6 = 64 min, 8 = 256 min), as a range you are 80% sure of: low_exp "
                     "is the 10% quantile, high_exp the 90% quantile.")

FLUSH_LINE = ("- `flush(summary)` clears this conversation so you can restart with a fresh approach. "
              "Your files, the task kit's record of evaluated candidates and the job log `experiments.jsonl` "
              "stay. Use it when an approach has stopped improving; `summary` is all you will remember.")


FLUSH_LINE_MLSBENCH = ("- `flush(summary)` clears this conversation so you can restart with a fresh approach. "
                       "Your workspace, your results ledger and your best evaluated workspace (`.taskkit/best/`) "
                       "stay. `summary` is all you will remember of this conversation.")


# MLS-Bench (domains/mlsbench.py): a job is the task's official evaluation of the visible
# settings (its `command` is ignored), there is no debug mode, and submit() takes the whole
# workspace. Only these two lines change; the tools and their arguments are the same as in
# training.
RUN_JOB_LINE = ("- `run_job(command, mode{forecast_args})` runs `command` as an experiment in `{workdir}` and reports its "
                "output, how long it took, and how much time is left. `mode=\"full\"` uses all the data you "
                "can see; `mode=\"debug\"` is a cheaper, noisier check on a subsample.{forecast_rule}")
RUN_JOB_LINE_MLSBENCH = ("- `run_job(command, mode{forecast_args})` runs the task's evaluation (see Evaluating "
                         "Candidates) on a copy of `{workdir}` and reports its results, how long it took, and "
                         "how much time is left. Only `mode=\"full\"` exists.{forecast_rule}")
SUBMIT_LINE = "- `submit(path)` submits your solution file and ends the session."
SUBMIT_LINE_MLSBENCH = ("- `submit(path)` submits your workspace as it is now and ends the session (`path` is "
                        "not used; pass \".\").")


def time_budget(budget_s: float, lam: float, workdir: str = WORKDIR,
                mention_thinking: bool = False, require_forecast: bool = False,
                flush_tool: bool = False, forecast_exp: bool = False, mlsbench: bool = False) -> str:
    price = PRICE_LAM.format(lam=lam) if lam else PRICE_ZERO
    args = ", low_exp, high_exp" if forecast_exp else (", low_minutes, high_minutes" if require_forecast else "")
    rule = FORECAST_EXP_RULE if forecast_exp else (FORECAST_RULE if require_forecast else "")
    template = TIME_BUDGET
    if mlsbench:
        assert RUN_JOB_LINE in template and SUBMIT_LINE in template
        template = (template.replace(RUN_JOB_LINE, RUN_JOB_LINE_MLSBENCH)
                    .replace(SUBMIT_LINE, SUBMIT_LINE_MLSBENCH))
    text = template.format(budget=ck.fmt_duration(budget_s), price=price, workdir=workdir,
                           thinking="thinking, " if mention_thinking else "",
                           forecast_args=args, forecast_rule=rule)
    if flush_tool:
        submit = SUBMIT_LINE_MLSBENCH if mlsbench else SUBMIT_LINE
        assert submit in text and "Four tools manage time" in text
        line = FLUSH_LINE_MLSBENCH if mlsbench else FLUSH_LINE
        text = text.replace("Four tools manage time", "Five tools manage time").replace(submit, line + "\n" + submit)
    return text


def render(header: str, title: str, sections: list[tuple[str, str]], budget_s: float,
           lam: float, workdir: str = WORKDIR, mention_thinking: bool = False,
           require_forecast: bool = False, flush_tool: bool = False, forecast_exp: bool = False,
           mlsbench: bool = False) -> str:
    body = [f"# {header}", "", f"# {title}", ""]
    for name, text in sections:
        body += [f"## {name}", "", text.strip(), ""]
    body.append(time_budget(budget_s, lam, workdir, mention_thinking, require_forecast, flush_tool,
                            forecast_exp, mlsbench))
    return "\n".join(body) + "\n"
