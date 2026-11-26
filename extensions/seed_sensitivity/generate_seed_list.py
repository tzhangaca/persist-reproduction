"""Deterministically generate the frozen post-confirmatory seed extension."""

from __future__ import annotations

import hashlib
import json


ORIGINAL_SEEDS = (20260916, 101, 202, 303)
NAMESPACE = "Persistence-FDH-seed-extension-v1"
ADDITIONAL_COUNT = 16


def generate_additional_seeds() -> tuple[int, ...]:
    """Return 16 unique nonzero uint32 values from a documented SHA-256 rule."""
    accepted: list[int] = []
    used = set(ORIGINAL_SEEDS)
    index = 1
    while len(accepted) < ADDITIONAL_COUNT:
        message = f"{NAMESPACE}|index={index}".encode("utf-8")
        digest = hashlib.sha256(message).digest()
        candidate = int.from_bytes(digest[:4], byteorder="big", signed=False)
        if candidate != 0 and candidate not in used:
            accepted.append(candidate)
            used.add(candidate)
        index += 1
    return tuple(accepted)


def build_record() -> dict[str, object]:
    additional = generate_additional_seeds()
    return {
        "schema": "persistence_seed_stability_seed_list_v1",
        "classification": "POST_CONFIRMATORY_DESIGN_FROZEN_BEFORE_NEW_MODEL_OUTCOMES",
        "hash_algorithm": "SHA-256",
        "namespace": NAMESPACE,
        "message_template": "Persistence-FDH-seed-extension-v1|index={index}",
        "index_origin": 1,
        "digest_to_integer": "first 4 digest bytes interpreted as unsigned big-endian uint32",
        "rejection_rule": "reject zero and any collision with an original or previously accepted seed",
        "stop_rule": "stop immediately after 16 additional seeds are accepted",
        "original_seeds": list(ORIGINAL_SEEDS),
        "additional_seeds": list(additional),
        "all_20_seeds_in_execution_order": [*ORIGINAL_SEEDS, *additional],
        "counts": {"original": 4, "additional": 16, "total": 20},
    }


def main() -> None:
    print(json.dumps(build_record(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
