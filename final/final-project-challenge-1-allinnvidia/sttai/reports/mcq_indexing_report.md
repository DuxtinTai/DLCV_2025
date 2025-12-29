# MCQ Indexing Report

- split: `val`
- total mcq samples: 153
- zero-based matches: 153
- one-based matches: 0
- unknown/other: 0

## Evidence
### Zero Based
- 4c0ef335b516b7a7067041093590450c → gt=5, regions=[0, 5]
- b6891eac3c3e851a41cf688e14c301c2 → gt=5, regions=[5, 11]
- 3778998d20e90e32f03e0bbff49cb707 → gt=1, regions=[1, 3]
- fe1ea9b2a9f2bfe4cb7bf7d7d60715a4 → gt=4, regions=[4, 10]
- 972417cde039cb0a9821824a78487c4e → gt=12, regions=[0, 12]

### One Based
- (none)

### Unknown
- (none)

## Findings
**Finding**: MCQ ground-truth answers align with zero-based region indices extracted from freeform rationales.
**Evidence**:
- 4c0ef335b516b7a7067041093590450c → gt=5, regions=[0, 5]
- b6891eac3c3e851a41cf688e14c301c2 → gt=5, regions=[5, 11]
- 3778998d20e90e32f03e0bbff49cb707 → gt=1, regions=[1, 3]
**Impact**: Normalizer and prompt instructions should treat MCQ answers as zero-based mask indices.
**Decision needed**: confirm whether evaluation expects the same zero-based format for test-time submissions.