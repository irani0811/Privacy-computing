"""Confirm SecretFlow can start a local two-party PYU simulation."""

import secretflow as sf


sf.init(parties=["alice", "bob"], address="local")
try:
    alice = sf.PYU("alice")
    bob = sf.PYU("bob")
    a = alice(lambda value: value + 2)(40)
    b = bob(lambda value: value * 2)(21)
    values = sf.reveal([a, b])
    if values != [42, 42]:
        raise RuntimeError(f"unexpected PYU values: {values}")
    print("SecretFlow two-party PYU smoke test passed")
finally:
    if hasattr(sf, "shutdown"):
        sf.shutdown()
