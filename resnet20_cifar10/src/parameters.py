"""A 35-bit application chain preserving the 3/38 bootstrap rescale ratios."""

from fhelium.config import (
    CkksParameters,
    ModulusChain,
    Preset,
    balanced_scales,
    ntt_primes,
)


def build_parameters() -> CkksParameters:
    base = CkksParameters.parse(Preset.slots32768_scale40_levels29_boot13)
    application = set(base.chain[13])
    tail = base.chain[13][-16:]
    removed = application - set(tail)
    kept = tuple(i for i in base.chain.prime_ids if i not in removed)
    ids = {old: new for new, old in enumerate(kept)}
    small = ntt_primes(20, base.ring.N, 1, direction="balanced", exclude=base.primes)
    primes = (
        tuple(base.primes[i] for i in kept)
        + small
        + tuple(base.primes[i] for i in base.spare_prime_ids)
    )
    a = len(kept)
    b, c, d = (ids[i] for i in base.chain[-1] if base.primes[i].bit_length() == 25)
    anchors = {0: (), 5: (a, b, c, d), 10: (a, b, c), 15: (a, b), 20: (a,), 25: (b,)}
    bases = []
    for level in range(14):
        bits = 45 + 35 * level
        anchor = anchors[bits % 30]
        count = (bits - sum(primes[i].bit_length() for i in anchor)) // 30
        bases.append(
            tuple(sorted((*anchor, *(ids[i] for i in tail[len(tail) - count :]))))
        )
    bases.extend(
        tuple(sorted({ids[i] for i in basis if i not in application} | set(bases[13])))
        for basis in base.chain.bases[14:]
    )
    return CkksParameters(
        ring=base.ring,
        primes=primes,
        chain=ModulusChain(bases, balanced_scales(primes, bases, 2.0**35)),
    )
