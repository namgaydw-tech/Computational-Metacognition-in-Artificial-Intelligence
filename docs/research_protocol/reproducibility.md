# Reproducibility policy

Every run writes a configuration snapshot, UTC and local timestamps, run ID, seed, Git commit and dirty flag, dataset hashes, model identifier and revision, dependency versions, device information, logs, metrics, warnings, and errors. Raw immutable inputs live under ignored `data/raw`; derived artifacts are content-addressed. Final results require at least three seeds and theory-clustered uncertainty intervals.

The stages `unit`, `smoke`, `pilot`, and `final` are mandatory metadata values. A pilot validates plumbing only. Final runs require a frozen protocol/configuration hash and sealed test labels.

