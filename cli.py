"""Command-line options shared by main.py, sweep.py and warmup.py.

  --quick              a small, fast version of the run, saved under
                       results/quick/ so it never mixes with real results
  --from latest        skip simulating: reload the newest saved run and
                       redraw its tables and charts (--from FOLDER for a
                       particular one)
  --strategies a,b     only these strategies (the comparison baseline is
                       always kept)
  --layouts a,b        only these layouts
  --seeds N            seeds 0..N-1
"""
import argparse
import glob
import os


def parse(description, quick_help, argv=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help=quick_help)
    p.add_argument("--from", dest="from_", metavar="FOLDER",
                   help="redraw tables and charts from a saved run instead "
                        "of simulating: 'latest' or a results folder")
    p.add_argument("--strategies", type=_names,
                   help="comma-separated strategies to include")
    p.add_argument("--layouts", type=_names,
                   help="comma-separated layouts to include")
    p.add_argument("--seeds", type=int, metavar="N",
                   help="use seeds 0..N-1")
    return p.parse_args(argv)


def _names(text):
    from strategies import current_name   # old strategy names still accepted
    return [current_name(t.strip()) for t in text.split(",") if t.strip()]


def pick(all_names, wanted, kind, keep=None):
    """all_names filtered to wanted (in their usual order). keep is a name
    that is always included, such as the comparison baseline."""
    if not wanted:
        return list(all_names)
    unknown = [w for w in wanted if w not in all_names]
    if unknown:
        raise SystemExit(f"Unknown {kind}: {', '.join(unknown)}. "
                         f"Choose from: {', '.join(all_names)}")
    if keep is not None and keep not in wanted:
        print(f"(also including {keep}: the comparisons are made against it)")
        wanted = list(wanted) + [keep]
    return [n for n in all_names if n in wanted]


def results_parent(sub, quick):
    """Where a script's run folders go: results/<sub> or results/quick/<sub>.
    main.py uses sub="" (its runs sit directly in results/)."""
    parts = ["results"] + (["quick"] if quick else []) + ([sub] if sub else [])
    return os.path.join(*parts)


def find_run(from_, parent, pattern, exclude=None):
    """The run folder named by --from: 'latest' is the newest folder in
    parent that holds a CSV matching pattern."""
    if from_ != "latest":
        if not os.path.isdir(from_):
            raise SystemExit(f"No such folder: {from_}")
        return from_
    candidates = [d for d in glob.glob(os.path.join(glob.escape(parent), "[[]*]"))
                  if find_csv(d, pattern, required=False, exclude=exclude)]
    if not candidates:
        raise SystemExit(f"No saved runs in {parent}/ to redraw from.")
    return max(candidates)      # folder names sort by date


def find_csv(folder, pattern, required=True, exclude=None):
    """The newest CSV in folder matching pattern and not containing the
    text exclude (None if there is none and required is False)."""
    found = sorted(f for f in glob.glob(os.path.join(glob.escape(folder),
                                                     pattern))
                   if exclude is None or exclude not in os.path.basename(f))
    if not found and required:
        raise SystemExit(f"No {pattern} in {folder}")
    return found[-1] if found else None


def chart_folder(run_folder, filtered):
    """Charts redrawn from a saved run go back into its folder. If only part
    of the run is shown, they go in a subset/ subfolder instead, so the full
    charts are not overwritten."""
    if not filtered:
        return run_folder
    out = os.path.join(run_folder, "subset")
    os.makedirs(out, exist_ok=True)
    return out


def keep_rows(rows, strategies=None, layouts=None, key="strategy"):
    """Rows of a saved run restricted to the chosen strategies and layouts."""
    return [r for r in rows
            if (strategies is None or r[key] in strategies)
            and (layouts is None or r["layout"] in layouts)]
