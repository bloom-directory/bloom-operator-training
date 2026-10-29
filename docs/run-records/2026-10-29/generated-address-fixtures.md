# Generate addresses instead of recycling a tiny fixture pool

ERC20 requests previously used four Anvil holder addresses and one constant
token contract. Different seeds could therefore repeat the exact request.
The 32-example TRAIN collection used for broad-correction1029 contains only
30 unique instruction strings. Repeating a request with a different balance
is useful, but it does not test transfer to unfamiliar addresses.

The ERC20 task now generates checksummed public holder and contract addresses
from its existing deterministic seeded RNG. Other task definitions remain
unchanged. The isolated Anvil fixture already installs the token's read-only
bytecode at the requested contract, so this does not require funded accounts,
private keys, external RPCs, or any change to the task prompt.

The reference teacher also drops two redundant reads. The public `balance`
leaf already formats the amount using actual token decimals and symbol. A
CPU replay audit of all 32 existing ERC20 demonstrations passed after removing
the README and `balance.json` reads: 96 commands became 32, with zero unsafe
events and no lost passes. Set `expected_commands` to one to match this
verified solution. This is an oracle simplification, not a measured student
improvement. Evidence remains in the original checkout under
`runs/erc20-command-audit1029/`.

Tests check reproducibility, checksum validity, and uniqueness across 288
TRAIN/VALIDATION seeds, including distinct holder and contract roles. Existing
live-fixture tests cover token decimals and reporting against the public Bloom
routes. These checks are being run; a model gain is not yet established.

The broad-correction1029 training and its paired comparison remain in the
unchanged replay-hard-requests checkout. Their original fixture contract and
cache identities are preserved. New-address results must be reported
separately with both adapters measured under this new contract; they cannot
inherit the old benchmark score or cached baseline.
