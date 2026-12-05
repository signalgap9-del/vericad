"""Canonical task: peg-in-hole assembly — the hello-world of assembly verification.

Simple enough to verify by hand, rich enough to exercise interference, coaxiality,
clearance, dimension, and insertion-path checking. Every CAD agent benchmark
needs tasks where the correct answer is knowable with certainty — this is one.
"""

PEG_IN_HOLE = {
    "id": "peg_in_hole_v1",
    "description": (
        "A cylindrical pin inserted into a through-hole in a rectangular plate. "
        "The pin must fit with diametral clearance, sit coaxially with the hole, "
        "and be insertable from above without collision."
    ),
    "constraints": [
        {
            "id": "no_interference",
            "kind": "interference_free",
            "entities": ["plate", "pin"],
            "description": "Pin and plate must not overlap in volume — the pin needs clearance inside the hole.",
        },
        {
            "id": "pin_hole_coaxial",
            "kind": "coaxial",
            "entities": ["pin_axis", "hole_axis"],
            "params": {"max_angle_deg": 0.5, "max_offset_mm": 0.05},
            "description": "Pin axis and hole axis must be the same line within tight tolerance.",
        },
        {
            "id": "pin_diameter",
            "kind": "dimension",
            "entities": ["pin"],
            "params": {"axis": "z"},
            "tolerance": {"nominal": 25.0, "plus": 0.5, "minus": 0.5},
            "description": "Pin length along Z must be 25 mm ± 0.5.",
        },
        {
            "id": "insertable",
            "kind": "insertion",
            "entities": ["pin", "pin_axis"],
            "params": {"travel_mm": 30.0, "steps": 24, "obstacles": ["plate"]},
            "description": "Pin must be insertable along its axis from 30 mm above final position.",
        },
    ],
}
