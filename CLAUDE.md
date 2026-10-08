Read README.md first. The user is casual and direct and wants verdicts, not surveys.

## Rules

- **A change is a challenger.** It trains on exactly the champion's budget and protocol: 4,000 steps × 262,144 tokens,
  with the same data, teacher and scorer. Changing the budget or protocol is the user's decision alone, and the
  champion reruns under it first.
- **Only a challenger that beats the champion on every score and on wall-clock replaces it.** A loser's files are
  deleted, and its code is reverted.
- **Commit only with the user's yes.**
- **Never work around a blocker.** If anything stops a run from following the protocol exactly (disk, data, GPU, a
  crash), stop and tell the user.
- **Nothing else goes in the repo:** no scripts, notes, reports, tests, comments, options, flags or second paths.
  Throwaway checks go in the scratchpad.
- **The box only trains.** Don't sync code to it while it's training.
- **The user owns budget and schedule.** Licenses are their concern at ship time. Decontamination against every eval
  still applies.
- **Smarter models are teachers only,** never weight donors.
