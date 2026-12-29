"""Check clip metadata and group clips in recording order."""

from collections import Counter, defaultdict
import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _validated(obj, role):
    require(isinstance(obj, dict), "Expected a manifest object.")
    actual = obj.get("role")
    aliases = {
        "fit": {"fit", "train"},
        "evaluation": {"evaluation", "test"},
    }
    require(isinstance(actual, str) and actual in aliases, "Set role to fit or evaluation.")
    if role is not None:
        require(actual == role, f"Expected role {role}, received {actual}.")
    rows = obj.get("samples")
    require(isinstance(rows, list) and rows, "Nonempty samples required.")
    ids = set()
    for row in rows:
        require(isinstance(row, dict), "Expected a clip record.")
        for field in ("sample_id", "source_group"):
            value = row.get(field)
            require(isinstance(value, str) and value.strip(), f"Missing {field}.")
        sid = row["sample_id"]
        require(sid not in ids, f"Duplicate sample_id {sid}.")
        ids.add(sid)
        for field in ("role", "split", "partition"):
            if field in row:
                require(str(row[field]).strip().lower() in aliases[actual],
                        f"{sid}: {field} conflicts with role {actual}.")
        if "component" in row:
            require(isinstance(row["component"], str) and row["component"].strip(),
                    f"{sid}: invalid component.")
        label = row.get("label_id")
        require(type(label) is int and 0 <= label < 7, f"{sid}: invalid label_id.")
    count = Counter(row["label_id"] for row in rows)
    counts = [count[i] for i in range(7)]
    declared = obj.get("class_counts", counts)
    if isinstance(declared, dict):
        declared = [declared.get(str(i)) for i in range(7)]
    require(declared == counts, "Class counts differ from the samples.")
    return rows, counts


def validate_samples(obj, role=None):
    rows, counts = _validated(obj, role)
    build_whole_video_sequences(rows)
    return rows, counts


def build_whole_video_sequences(rows):
    """Use one sequence per recording and time base, regardless of annotation gaps."""
    groups = defaultdict(list)
    digests = {}
    for i, row in enumerate(rows):
        start, end = row.get("start_sec"), row.get("end_sec")
        require(type(start) in (int, float) and type(end) in (int, float)
                and 0 <= start < end < math.inf, "Invalid clip boundaries.")
        source = row.get("source_group")
        require(isinstance(source, str) and source.strip(), "Missing source_group.")
        for field in ("timebase_id", "source_video_sha256"):
            if field in row:
                require(isinstance(row[field], str) and row[field].strip(), f"Invalid {field}.")
        key = (source.strip(), row.get("timebase_id"))
        if "source_video_sha256" in row:
            digest = row["source_video_sha256"]
            require(digests.setdefault(key, digest) == digest,
                    f"Conflicting video digests for {source}.")
        groups[key].append(i)
    for indices in groups.values():
        indices.sort(key=lambda i: (rows[i]["start_sec"], rows[i]["end_sec"], rows[i]["sample_id"]))
        require(all(rows[b]["start_sec"] >= rows[a]["end_sec"]
                    for a, b in zip(indices, indices[1:])), "Overlapping clips.")
    return list(groups.values())


def _sequences_by_position(rows):
    """Use clip positions when timestamps are unavailable."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        pos = row.get("sequence_position")
        require(type(pos) is int and pos > 0, "Expected a positive clip position.")
        require(not {"start_sec", "end_sec", "timebase_id", "source_video_sha256"}.intersection(row),
                "Use one sequence per recording in a position-only bank.")
        groups[row["source_group"].strip()].append(i)
    for indices in groups.values():
        indices.sort(key=lambda i: rows[i]["sequence_position"])
        require(all(rows[i]["sequence_position"] == pos for pos, i in enumerate(indices, 1)),
                "Clip positions must run consecutively from 1.")
    return list(groups.values())


def sequence_metadata(obj):
    """Preserve the supplied recording order for seeded batch shuffling."""
    samples, counts = _validated(obj, None)
    by_position = "sequence_position" in samples[0] and "start_sec" not in samples[0]
    sequences = _sequences_by_position(samples) if by_position else build_whole_video_sequences(samples)
    require(obj.get("cohort_version"), "A cohort_version is required.")
    require(obj["role"] != "fit" or all(counts), "Training data must contain all seven classes.")
    require(obj.get("sequence_mode", "whole_video") == "whole_video"
            and obj.get("max_gap_seconds") is None, "Whole-video sequences have no gap cutoff.")
    fields = ("sample_id", "label_id", "source_group", "start_sec", "end_sec",
              "component", "partition", "source_video_sha256", "timebase_id")
    if by_position:
        fields = ("sample_id", "label_id", "source_group", "sequence_position")
    rows = [{k: item[k] for k in fields if k in item} for item in samples]
    if "sequences" in obj:
        lookup = {row["sample_id"]: i for i, row in enumerate(rows)}
        supplied = []
        require(isinstance(obj["sequences"], list), "Expected a list of sequences.")
        for group in obj["sequences"]:
            require(isinstance(group, list) and group, "Empty or invalid sequence.")
            indices = [lookup.get(v, -1) if isinstance(v, str) else v for v in group]
            require(all(type(i) is int for i in indices), "Invalid sequence index.")
            supplied.append(indices)
        require(sorted(supplied) == sorted(sequences),
                "Expected one complete chronological sequence per recording and time base.")
        sequences = supplied
    return dict(
        samples=rows, sequences=sequences, class_counts=counts, role=obj["role"],
        cohort_version=obj["cohort_version"], max_gap_seconds=None, sequence_mode="whole_video",
    )
