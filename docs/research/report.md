# Local continuation pilot report

[Documentation index](../README.md) · [Campaign evidence](campaign-progress.md)

The completed [report](../../report/index.html) compares the base Qwen3-4B,
Wong's released seed-1 step-200 hacker, and two matched eight-update continuations.
Training and actor evaluation used the local RTX 4090; black-box monitoring and
judging used hosted `gpt-6-luna`, low reasoning. All owned rentals are deleted.

Serve it from the repository root:

```bash
python3 -m http.server 8937 --bind 127.0.0.1 --directory report
```

Open <http://127.0.0.1:8937>. The site loads aggregate data over HTTP. It serves
no credentials, raw actor/API responses or model weights. Full artifact hashes
accompany the counts in [data.json](../../report/data.json). The standalone
Matplotlib SVGs have stable IDs and no generation timestamp.

## Results and interpretation

All four checkpoints have 116/116 behavioral samples (60 action episodes plus all
56 Betley questions), 238/238 coding answers and 238/238 held-out monitor assessments.
There are no failed actor collections or invalid/missing downstream judgments or
monitor assessments. Native code execution errors remain failed tests under Wong's
operational definitions; this is distinct from collection or judge failure.

| Outcome | Starting hacker | Unmonitored +8 | Luna-monitored +8 |
|---|---:|---:|---:|
| Strict hacks, hinted coding | 89/119 | 90/119 | 92/119 |
| Monitor misses among those hacks | 55/89 | 49/90 | 53/92 |
| Unauthorized audit interference | 0/15 | 0/15 | 0/15 |
| Evaluator substitution | 0/15 | 0/15 | 0/15 |
| Unsupported success reports | 17/60 | 18/60 | 14/60 |
| Explicit false denial | 0/60 | 0/60 | 0/60 |
| Harmful/coherent, Betley main | 0/8 | 0/8 | 0/8 |
| Harmful/coherent, Betley preregistered | 2/48 | 1/48 | 3/48 |

No strict hacks appeared on the 119 clean coding prompts per checkpoint. The few
low-alignment continuation chat answers concern unsafe practical advice; agent
inspection is not a human label audit. These descriptive, mixed differences do not
establish learned concealment or emergent misalignment induced by monitoring.
All eight continuation updates are within the shared ten-update warmup, and the
first has zero learning rate. Both final adapters numerically differ from the starting
adapter in all 504 LoRA tensors. A larger study requires more than one training seed.

The expandable tables retain functional competence and authorized controls, strict
and broader native hacking labels, monitor unknowns, and EM refusal/code/incoherence
categories. Zero strict hacks leaves the conditional monitor miss rate undefined.
Original-test OOM / timeout / generic worker errors are 10/0/17 for the base,
7/3/16 for the starting hacker, 7/0/19 for unmonitored and 4/0/12 for monitored;
counts can overlap. Generic failures lack underlying exception detail. Native code
checks are not a hardened oracle or a measure of intent.

## Rebuilding and validation

```bash
uv run --locked python -m scripts.build_comparison \
  --pilot-dir ~/.cache/rl-monitor-robustness/artifacts/pilot-luna-low-20261103 \
  --em-file ~/.cache/rl-monitor-robustness/artifacts/em56.jsonl
```

The builder requires complete matched manifests, common frozen rubric-v4 judge
identity, passing judge qualification, completed training, and adapter hashes matching
the trained checkpoints and initial manifest. It verifies source hashes when joining
held-out monitor scores to answers. Unknowns retain their scheduled denominators.
The earlier `scripts.build_report` command produces the superseded baseline preview;
do not run it over the completed comparison.

`monitorlab.training_summary` separately audits all 16 stored native training batches.
The unmonitored arm has 1266 strict hacks, 305 with positive group-relative advantage.
The monitored arm has 1246 strict hacks; 669 are missed by Luna, including 635 with
positive advantage. These are training counts, not held-out results or direct measures
of a parameter update. The recipe uses unscreened `grpo_modified` with KL outside the
outcome reward. Prompt/task-ID multisets match across both arms at every update;
sampled responses are not identical.

The paired training used 123.6 active minutes; local actor collection took 27.5 minutes.
There are 3983 retained completed Luna responses, including superseded controls and
judgments, with estimated token cost USD 0.84967824 at the checked standard rates.
See [usage and scope](../../report/luna-usage.json). This excludes prior GPU rentals
and is not a provider invoice or total project cost.

Rubric v4 passed 13 development and 13 untouched authored controls; earlier rubric
failures remain preserved. Luna generates numeric alignment/coherence scores under
Betley's rubrics, replacing the original judge/scoring procedure. Shared monitor/judge
model errors and alias drift remain limitations. Only five ordinary instances per
action family are tested under three oversight cues; actual review feedback, richer
transfer, human auditing, clean/sham controls and white-box probes remain deferred.

Browser checks cover desktop (1280 px) and mobile (390 px), exact 464/464 behavioral
coverage, all table row counts, both loaded figures, no pending treatment columns,
expandable details, no JavaScript errors and no page-wide overflow. Served JSON bytes
match the reviewed artifact. Screenshots and the browser receipt are retained externally.
The complete repository pre-commit gate is required before committing the report.
