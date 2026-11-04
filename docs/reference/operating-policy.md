# Operating policy

[Documentation index](../README.md)

**Current scope:** the user requested four newly trained, from-base arms and selected
400 updates per arm. See the [current campaign](../research/from-base-campaign.md).
This supersedes earlier pilot duration and continuation-only limits below.
Local RTX 4090 use remains authorized; rentals remain unauthorized. Hosted Luna
remains the black-box monitor and judge. Earlier limits describe the historical pilot.

Use Codex for agent work. Do not invoke Claude services, CLI, or agents without a new
explicit user instruction. Papers and existing upstream dependencies may mention Claude;
that is not authorization to execute them.

## Shared GPU budget

User policy supplied for this project, confirmed 2026-09-30:

- Up to USD 40/hour combined across all providers, accounts, agents, sessions and projects:
  autonomous spending for authorized work.
- Above USD 40 through USD 80/hour: user approval for the concrete plan and combined rate
  before increasing spend.
- Above USD 80/hour: explicit approval of the higher ceiling.
- USD 80/hour is not standing approval; reuse approvals only within their stated scope,
  rate, duration and constraints.

Before any spend-increasing provider action, freshly check billing and current recurring
compute/storage across Runpod and Vast.ai, include pending known changes and the proposed
full hourly rate, and compare the combined total with those tiers. Bound runtime and
metered transfer separately. No separate shared launch lock or reservation ledger is
required. Preserve required outputs before retiring owned resources.

R2 uploads and archival storage are exempt from GPU-provider billing/admission checks.
This exception does not cover GPU compute or associated provider storage. These are agent
operating limits, not a provider-enforced cap.

On 2026-11-03 the user authorized implementing and running the experiment campaign and
publishing a concise results website. Training qualification and owned provider rentals
have started; see [campaign progress](../research/campaign-progress.md). This authorization
supersedes the earlier prepare-only boundary. The shared spending limits still apply.

The user corrected the implementation on 2026-11-03: use hosted Luna with low or medium
reasoning for black-box monitors; only activation/probe monitors run locally. They also
requested substantially less compute. All owned GPU compute was stopped or deleted.
The immediate plan is a one-seed, eight-update matched feasibility pilot with at most
one training GPU, a 90-minute GPU limit and a USD 10 total planning ceiling. Establish
API usage on calibration before estimating its cost. Do not automatically resume the
original nine-run, 400-update campaign. Preserve checkpoint custody during retirement;
stopped provider disk remains billable until copied and deleted.

Later on 2026-11-03, the user further specified: avoid GPUs entirely if possible,
and notify them if more capacity than local hardware is needed. This supersedes
automatic execution of the eight-update pilot as well as the earlier rental authority
for this project. A newly started A100 (`59007567`) was immediately stopped and its
actual exited/intended-stopped state verified. Do not restart it or launch another
rental automatically. The local machine has one RTX 4090 with 24 GB VRAM; this is
inventory, not evidence that the existing 80 GB training configuration fits it.
Continue CPU development, analysis and hosted Luna monitoring/judging. Bring any
remaining GPU requirement, adaptation and expected runtime to the user before execution.

The user subsequently clarified: "You can avoid rented GPUs, but the local one is
fine to use." Local RTX 4090 execution is now authorized. Rental launch/restart remains
unauthorized. Qualify the explicit `local-24gb` profile: CPU parameter/optimizer offload,
microbatch one with unchanged effective batch, gradient checkpointing, eager rollout
inference, and reduced concurrent generation count. These are memory/execution changes,
not a reduction in prompts, generations, tokens or optimizer updates. Preserve their
resolved configuration and remeasure throughput before choosing the bounded pilot run.

Measured local updates took five to six minutes before hosted monitor latency. The
agent's initial 90-minute planning limit was therefore amended to a two-hour combined
local training ceiling before the monitored arm started. After monitored updates took
358, 851 and 671 seconds, the limit was amended to 160 active training minutes; the
334.67-second between-arm idle interval is excluded separately. Local actor evaluation
has a separate 60-minute guard. The eight-update arms, algorithm, data and USD 10 API
planning ceiling remain fixed. The original execution manifest and separate runtime
amendment chain/guard are retained; this does not authorize renting additional hardware.
