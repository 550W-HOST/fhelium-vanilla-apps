"""Nineteen application levels; the last linear transition has about fifty bits."""

from fhelium.config import (
    CkksParameters,
    ModulusChain,
    Preset,
    balanced_scales,
    ntt_primes,
)


def build_parameters() -> CkksParameters:
    base = CkksParameters.parse(Preset.slots32768_scale40_levels29_boot13)
    old_tail = base.chain[13]
    tail = old_tail[-18:]
    spare = tuple(i for i in range(len(base.primes)) if i not in base.chain.prime_ids)
    removed = (set(old_tail) - set(tail)) | set(spare[:2])
    kept = tuple(i for i in base.chain.prime_ids if i not in removed)
    spare = tuple(i for i in spare if i not in removed)
    remap = {old: new for new, old in enumerate(kept)}
    terminal = ntt_primes(20, base.ring.N, 2, direction="balanced", exclude=base.primes)
    linear = ntt_primes(
        25, base.ring.N, 2, direction="balanced", exclude=base.primes + terminal
    )
    small = terminal + linear
    auxiliary = tuple(base.primes[i] for i in spare[:-1]) + ntt_primes(
        25, base.ring.N, 1, direction="down", exclude=base.primes + small
    )
    primes = tuple(base.primes[i] for i in kept) + small + auxiliary
    anchors = tuple(range(len(kept), len(kept) + len(small)))
    app = [anchors[:2]]
    for level in range(1, 20):
        count = level - 1
        app.append(
            tuple(sorted((*anchors, *(remap[i] for i in tail[len(tail) - count :]))))
        )
    old_application = set(old_tail)
    bootstrap = tuple(
        tuple(
            sorted({remap[i] for i in basis if i not in old_application} | set(app[-1]))
        )
        for basis in base.chain.bases[14:]
    )
    bases = tuple(app) + bootstrap
    chain = ModulusChain(bases, balanced_scales(primes, bases, 2.0**30))
    return CkksParameters(ring=base.ring, primes=primes, chain=chain)
