# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo==0.26.1"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Can two workers finish six reports on time?

    Six requests arrive in ten seconds. The first free worker takes the next
    report in arrival order. Each deadline runs from arrival to finish.
    How much sooner does report F finish with a third worker?
    """)
    return


@app.cell
def _():
    # Each pair gives the arrival time and running time in seconds.
    reports = ((0, 45), (0, 30), (0, 18), (5, 12), (10, 10), (10, 15))
    return (reports,)


@app.cell
def _():
    def schedule(reports, workers, deadline):
        """Assign reports in arrival order, breaking ties by input order."""
        available = [0] * workers
        rows = []
        for arrival, duration in reports:
            worker = min(range(workers), key=lambda i: available[i])
            start = max(arrival, available[worker])
            finish = start + duration
            available[worker] = finish
            rows.append({
                "worker": worker + 1,
                "arrival": arrival,
                "start": start,
                "finish": finish,
                "due": arrival + deadline,
                "wait": start - arrival,
                "late": finish > arrival + deadline,
            })
        return rows

    return (schedule,)


@app.cell(hide_code=True)
def _(mo, reports):
    workers = mo.ui.slider(
        1, len(reports), step=1, value=2, label="Workers", show_value=True
    )
    deadline = mo.ui.slider(
        30, 120, step=1, value=60, label="Deadline in seconds", show_value=True
    )
    mo.hstack([workers, deadline], justify="start", wrap=True, gap=2)
    return deadline, workers


@app.cell(hide_code=True)
def _(deadline, reports, schedule):
    schedules = {
        n: schedule(reports, n, deadline.value) for n in range(1, len(reports) + 1)
    }
    minimum = next(
        (n for n, jobs in schedules.items() if all(not job["late"] for job in jobs)),
        None,
    )
    return minimum, schedules


@app.cell(hide_code=True)
def _(minimum, mo, schedules, workers):
    rows = schedules[workers.value]
    _late = sum(row["late"] for row in rows)
    _wait = max(row["wait"] for row in rows)
    _best = f"Fewest workers **{minimum}**" if minimum else "**No count works**"
    mo.md(f"""
    **{_late} of {len(rows)} late** · Longest wait **{_wait} s** · {_best}

    Stripes show waiting, solid bars show running and the vertical line marks
    each deadline. W identifies the worker.
    """)
    return (rows,)


@app.cell(hide_code=True)
def _(mo, rows, schedules):
    # Keep the time axis fixed as workers are added or removed.
    _end = max(schedules[1][-1]["finish"], rows[-1]["due"])
    _chart = []
    for _i, _row in enumerate(rows):
        _name = chr(65 + _i)
        _arrive, _start, _finish, _due = (
            _row[k] for k in ("arrival", "start", "finish", "due")
        )
        _wait, _run = _row["wait"], _finish - _start
        _status = f"<b>{_finish - _due} s late</b>" if _row["late"] else "On time"
        _chart.append(f"""
        <tr>
          <th scope="row">{_name} · W{_row['worker']}</th>
          <td>
            <div role="img" aria-label="Arrives at {_arrive} s, starts at {_start} s,
                finishes at {_finish} s, due at {_due} s"
                style="position:relative;height:1rem;background:rgba(128,128,128,.12)">
              <span style="position:absolute;inset-block:0;left:{_arrive/_end:.4%};
                width:{_wait/_end:.4%};background:repeating-linear-gradient(
                135deg,currentColor 0 1px,transparent 1px 5px)"></span>
              <span style="position:absolute;inset-block:0;left:{_start/_end:.4%};
                width:{_run/_end:.4%};background:#0d9488"></span>
              <span style="position:absolute;inset-block:-.2rem;left:{_due/_end:.4%};
                border-left:2px solid currentColor"></span>
            </div>
          </td>
          <td>{_wait} + {_run} s</td><td>{_status}</td>
        </tr>
        """)
    mo.Html(f"""
    <div style="overflow-x:auto">
    <table aria-label="Report schedule in seconds" style="width:100%;min-width:28rem;font-size:.9rem">
      <thead><tr>
        <th scope="col">Report</th>
        <th scope="col" style="width:60%;min-width:5rem">
          <div style="display:flex;justify-content:space-between">
            <span>0 s</span><span>{_end} s</span>
          </div>
        </th>
        <th scope="col">Wait + run</th><th scope="col">Result</th>
      </tr></thead>
      <tbody>{"".join(_chart)}</tbody>
    </table>
    </div>
    """)
    return


@app.cell(hide_code=True)
def _(mo, reports, schedules):
    _two, _three = schedules[2][-1], schedules[3][-1]
    _run = reports[-1][1]
    _longest = max(duration for _, duration in reports)
    mo.md(f"""
    ### Follow report F with a 60 s deadline

    With two workers, F waits **{_two['wait']} s** and runs for **{_run} s**,
    missing the 60 s deadline by **{_two['wait'] + _run - 60} s**. With three,
    F waits **{_three['wait']} s** and finishes **{_three['wait'] + _run} s** after arrival.

    **Try {_longest - 1} s.** Report A alone takes {_longest} s. Even a worker
    ready at arrival will miss that deadline. Finishing exactly on time counts.

    This replay assumes equally fast workers, an empty queue and no startup
    time, retries or competition for resources.

    Synthetic timings from [Primitive’s six-report example](https://github.com/primitivesystemsdev/examples/blob/eb80d0b91d8a46dd7d6ce48e42e767986014ae56/examples/dify/worker_planner/planner.py).
    """)
    return


if __name__ == "__main__":
    app.run()
