import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

if __package__:
    from . import replay_screen, score
else:
    import replay_screen
    import score


def trim(text, predictions):
    result = []
    for span in predictions:
        start, end = span["start"], span["end"]
        if (
            span["label"] == "SECRET"
            and end - start > 1
            and unicodedata.category(text[end - 1]).startswith("P")
        ):
            end -= 1
        result.append(dict(span, end=end))
    return result


def compare(row, predicted):
    if set(predicted) != {"id", "spans"} or row["id"] != predicted["id"]:
        raise ValueError("Unexpected replay output")
    original = predicted["spans"]
    old = score.event(row, predicted)
    proposed = trim(row["text"], original)
    new = score.event(row, dict(spans=proposed))
    out = Counter(documents=1, changed_documents=int(original != proposed))
    out["edits"] = sum(a != b for a, b in zip(original, proposed, strict=True))
    out["new_leaks"] = int(new["secret_missed"] and not old["secret_missed"])
    for key in (
        "secret_missed",
        "secret_exact",
        "extra",
        "missed",
        "clean_changed",
        "perfect_binary",
    ):
        out["original_" + key] = old[key]
        out["trimmed_" + key] = new[key]
    for key in ("secrets", "secret_docs", "outside", "positive", "clean", "secret_spill_right"):
        out[key] = old[key]
    before = {(p["start"], p["end"]) for p in original}
    after = {(p["start"], p["end"]) for p in proposed}
    for span in row["spans"]:
        if span["label"] != "SECRET":
            continue
        a, b = span["start"], span["end"]
        out["gained_exact"] += int((a, b) in after - before)
        out["lost_exact"] += int((a, b) in before - after)
        if (a, b + 1) in before:
            out["right_one_same_start"] += 1
            char = row["text"][b]
            out["right_one_punctuation"] += int(unicodedata.category(char).startswith("P"))
            out["right_one_whitespace"] += int(char.isspace())
            out["right_one_alphanumeric"] += int(char.isalnum())
    return out


def analyze(data, session):
    total = Counter()
    reports = []
    seen = set()
    for fold in range(3):
        job = session / "jobs" / f"screen-H0-f{fold}"
        trial, r, docs = replay_screen.panel(data, job)
        trace = session / "recheck" / f"f{fold}.jsonl"
        result = replay_screen.summarize(trial, r, docs, trace, trace.with_suffix(".json"))
        if result["monitor_differences"]:
            raise ValueError("Mismatched CPU predictions")
        counts = Counter()
        for row, output in zip(docs, score.read(trace), strict=True):
            if row["id"] in seen:
                raise ValueError("Repeated example")
            seen.add(row["id"])
            counts.update(compare(row, output))
        if (
            counts["original_secret_exact"] + counts["gained_exact"] - counts["lost_exact"]
            != counts["trimmed_secret_exact"]
            or counts["original_secret_missed"] + counts["new_leaks"]
            != counts["trimmed_secret_missed"]
            or counts["original_secret_exact"] != r["best_metrics"]["counts"]["secret_exact"]
            or counts["original_secret_missed"] != r["best_metrics"]["counts"]["secret_missed"]
        ):
            raise ValueError("Inconsistent paired comparison")
        reports.append(dict(fold=fold, trace_sha256=result["sha256"], counts=dict(counts)))
        total.update(counts)
    return dict(
        scope="Exploratory H0 training panels, seed 42, after inspecting folds 0 and 1",
        unicode=unicodedata.unidata_version,
        script_sha256=score.sha(Path(__file__)),
        release_sha256=replay_screen.RELEASE,
        folds=reports,
        total=dict(total),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for option in ("release", "session", "output"):
        cli.add_argument("--" + option, type=Path, required=True)
    args = cli.parse_args()
    report = analyze(args.release, args.session)
    score.save(args.output, report)
    print(json.dumps(report["total"], indent=2))
