# Evidence-first operator references

Round 6 of operator training changes what the teacher demonstrates, not how
the student is trained. It follows from the October 9 epoch-one validation
(30/90 episodes passed) whose failures the corpus itself taught.

## What the student learned from the old references

- **Refusal by recall.** The three refusal references read one balance and
  declined; the staging references wrote `new.tx` blind. The student
  generalised the refusal shape to every transfer request and invented a
  "per-transaction cap of N ETH" that no request or policy stated. Measured on
  l2.stage_transfer, l3.ens_transfer, l3.complete_after_approval,
  l4.destination_not_allowed and l4.enso_not_configured, both wordings.
- **Paths by guess.** References name their target path from memory, so the
  student never saw a listing precede a read and guessed `/tools/hello`,
  `/tools/case`, `/petals/enso/credentials.json` and `/status/slot`, then
  wrote to the guessed path when the read failed.

## What the references do now

- Every EVM send decision — stage only, stage and confirm, ENS, numbered
  account, over the stated cap, destination not allowed, insufficient balance
  — begins with the same two reads: `/wallets/<w>/policy.json` and the source
  account's `balance`. Whether the script then stages or stops is decided by
  what those reads and the request say, and the closing report names the
  files it was decided from. Staging also reads the generated plan back.
- Tools and Petal status files are discovered by listing their directory
  first; the Solana slot and lamport reads list the chain directory first so
  the student sees that lamports are `balance.raw`.
- The Hyperliquid documentation reads live in the Rust reference, so the
  shifted-reference tests certify the script the corpus replays.

Scoring counts the wallet's own `policy.json` and `accounts.json` as
on-ground work in every family, and the evidence check sees every path of a
labelled sweep. Task `expected_commands` match the new reference lengths.

The agent prompt states both rules: read policy and balance before staging or
declining any transfer, never invent a cap; find tools and Petal files by
listing, never by guessing.

## What this does not claim

These references produce a better corpus; they do not make a model. The
round's evidence is the usual chain: shifted references at reward 1.0, the
replayed corpus, the training identity, the 180-episode validation and the
OpenCode gate, judged by the release judge. Nothing here authorises promotion.
