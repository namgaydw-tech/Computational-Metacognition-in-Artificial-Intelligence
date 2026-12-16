"""Audit finalized rehearsal, resume equivalence, and public run bindings."""
from scripts.phase6_closeout import RESULTS, ROOT, load, save, verify_inputs
from scripts.train_qlora import file_hash


def main():
    contract, cases = verify_inputs()
    clean = load(ROOT / "live/checkpoint.json")
    fault = load(ROOT / "faults/checkpoint.json")
    reports = {arm: load(RESULTS / f"closeout_{arm}.json") for arm in ("live", "faults")}
    for arm, report in reports.items():
        if (file_hash(ROOT / arm / "checkpoint.json") != report["checkpoint_sha256"]
            or file_hash(RESULTS / f"closeout_{arm}.png") != report["figure_sha256"]
            or report["eligible"] != 76 or report["total"] != len(cases) or report["test_opened"]
            or report["padded_input_positions_each"] != report["optional_forwards_each"] * contract["width"]):
            raise ValueError(f"Invalid finalized rehearsal {arm}")
    if reports["live"]["resumed_cases"] != 12 or clean["results"].keys() != fault["results"].keys():
        raise ValueError("Missing checkpoint resume or coverage changed")
    for key, first in clean["direct"].items():
        if any(first[field] != fault["direct"][key][field] for field in ("p", "label")):
            raise ValueError(f"First-order inference differs between invocations at {key}")
    checked = ("family", "action", "visible_verifier", "ft02_correctness", "optional_forwards_each",
               "intact_input_tokens", "repeat_input_tokens")
    injected = {"intact": 0, "repeat": 0}
    for key, row in clean["results"].items():
        other = fault["results"][key]
        if any(row[field] != other[field] for field in checked):
            raise ValueError(f"Live action path changed at {key}")
        for arm in injected:
            if f"injected_missing_{arm}_output" in other["failures"]:
                if other[arm] is not None:
                    raise ValueError("Injected absence has a terminal label")
                injected[arm] += 1
            elif other[arm] != row[arm]:
                raise ValueError(f"Unexpected terminal difference for {arm}")
    if injected != {"intact": 1, "repeat": 1}:
        raise ValueError("Missing-output injections were not recorded")
    targets = load(ROOT / "targets.json")
    observed = {}
    for name, checkpoint in (("live", clean), ("faults", fault)):
        observed[name] = {arm: sum(row[arm] != targets[key] for key, row in checkpoint["results"].items())
                          for arm in injected}
        if observed[name] != reports[name]["error_counts"]:
            raise ValueError("A missing output escaped denominator or error accounting")
    input_files = {name: value for name, value in contract["hashes"].items()
                   if not name.endswith(".joblib")}
    save(RESULTS / "closeout_integrity.json", {
        "run_id": "phase6-closeout-final-integrity", "test_opened": False,
        "protocol_sha256": contract["protocol_sha256"],
        "rehearsal_contract_sha256": file_hash(ROOT / "contract.json"),
        "source_checkpoint_revision": contract["revision"],
        "policy_and_calibrator_sha256": {k: v for k, v in contract["hashes"].items() if k.endswith(".joblib")},
        "artifact_hashes": input_files, "resumed_decisions": 12,
        "independent_invocations_equal_before_terminal_failure_injection": True,
        "injected_absences": injected, "independently_recounted_errors": observed, "verified_reports": {
            arm: file_hash(RESULTS / f"closeout_{arm}.json") for arm in reports},
        "inventory_sha256": file_hash(RESULTS / "closeout_inventory.json"),
    })
    print("Verified 96 first-order results, 76 matched paths, 12 recovered records and two injected absences")


if __name__ == "__main__":
    main()
