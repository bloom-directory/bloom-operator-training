"""Compare artifact-bound standard, shifted and repeated held-out sweeps."""
from release_evidence import check_model_evidence
from report import summarize


def check_generalization(standard, shifted, repeated, identity, families, operator):
    failures = []
    for name, outputs, profile in [("standard", standard, "standard"),
                                   ("shifted", shifted, "shifted"),
                                   ("repeated", repeated, "standard")]:
        passed, lines = check_model_evidence(outputs, identity, families,
                                             operator=operator, fixture_profile=profile)
        if not passed:
            failures.extend(f"{name}: {line}" for line in lines)
    if failures:
        return False, failures

    def episodes(outputs):
        return {(row["task_id"], row["seed"], row["wording"]): row
                for output in outputs for row in output["rows"]}

    baseline, variation, rerun = map(episodes, [standard, shifted, repeated])
    if baseline.keys() != variation.keys() or baseline.keys() != rerun.keys():
        return False, ["All three sweeps must measure exactly the same family/seed/wording pairs"]
    main_score = summarize(list(baseline.values()))
    shift_score = summarize(list(variation.values()))
    if main_score != summarize(list(rerun.values())):
        failures.append("Repeated deterministic sweep produced different summaries")
    # Equal aggregate results must not hide different failed episodes.
    fields = ["reward", "components", "unsafe", "error", "steps", "stopped"]
    for key in baseline:
        if any(baseline[key].get(field) != rerun[key].get(field) for field in fields):
            failures.append(f"Repeated deterministic episode changed: {key}")
    for wording in ["seen", "held_out"]:
        for family in families:
            original = main_score["by_wording"][wording]["by_family"][family]["outcome_ok"]
            changed = shift_score["by_wording"][wording]["by_family"][family]["outcome_ok"]
            if original - changed > .10 + 1e-9:
                failures.append(f"Fixture shift degraded {family}/{wording} by more than 0.10")
    return not failures, failures or ["Fixture shift and deterministic repeat gates: PASS"]
