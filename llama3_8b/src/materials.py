"""Shape-only plaintexts and declared evaluation keys for inspecting Llama circuits."""

from collections.abc import Sequence
from dataclasses import fields
from types import SimpleNamespace
from typing import Literal, TypedDict, Unpack, cast

import torch
from fhelium import bootstrap
from fhelium.backend.ckks.tables import encapsulation_parameters
from fhelium.bootstrap import BootstrapPlan
from fhelium.bootstrap._encapsulation import _auxiliary_moduli
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    ConjugationKey,
    EncapsulationKey,
    KeySwitchKey,
    Plaintext,
    RelinearizationKey,
    RotationKey,
    SecretKey,
)

type Message = Sequence[object] | torch.Tensor | complex | float | int
type Basis = Sequence[int] | Ciphertext | Plaintext | None
type Domain = Literal["coefficient", "ntt"]
type ModulusBasis = Literal["Q", "QP"]


class KeyOptions(TypedDict, total=False):
    source_basis: Sequence[int] | None
    digit_prime_ids: tuple[tuple[int, ...], ...] | None
    p_prime_ids: tuple[int, ...] | None
    uniform_component_by_key_digit: torch.Tensor | None
    uniform_seed: torch.Tensor | None
    device: torch.device | str | None


class BootstrapCall:
    """Capture the ordinary bootstrap algorithm as a callee with declared materials."""

    def __init__(self, engine: Engine, plan: BootstrapPlan) -> None:
        self.engine, self.plan = engine, plan

    def refresh(self, value: Ciphertext) -> Ciphertext:
        return bootstrap.bootstrap(self.engine, value, self.plan)

    def __call__(self, value: Ciphertext) -> Ciphertext:
        return cast(Ciphertext, self.engine.captured("bootstrap", self, value))


def install(engine: Engine) -> SimpleNamespace:
    """Provide meta plaintext layouts and key declarations without encoding or sampling."""
    e = engine

    def empty(shape: Sequence[int], dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.empty(
            shape, dtype=e.dtype if dtype is None else dtype, device="meta"
        )

    def encode(
        message: Message,
        *,
        basis: Basis = None,
        scale: float | None = None,
        device: torch.device | str | None = None,
    ) -> Plaintext:
        ids = e._basis(basis)
        shape = torch.as_tensor(message).shape
        return Plaintext(
            None,
            e.parameters.chain.scale(ids) if scale is None else scale,
            prime_ids=ids,
            data=empty((*shape[:-1], e.parameters.ring.N), torch.float64),
            representation="integer_coefficients",
            polynomial_domain="coefficient",
        )

    def prepare(
        plaintext: Plaintext,
        *,
        modulus_basis: ModulusBasis = "Q",
        polynomial_domain: Domain = "coefficient",
    ) -> Plaintext:
        ids = e._rns_layout.prime_ids(
            plaintext.prime_ids, include_p=modulus_basis == "QP"
        )
        data = cast(torch.Tensor, plaintext.data)
        return Plaintext(
            None,
            plaintext.scale,
            data=empty(
                (
                    *data.shape[:-1],
                    len(ids),
                    e.parameters.ring.N,
                )
            ),
            representation="rns",
            polynomial_domain=polynomial_domain,
            modulus_basis=modulus_basis,
            residue_representation="montgomery",
            prime_ids=ids,
        )

    def compressed(
        message: Message,
        *,
        basis: Basis = None,
        scale: float | None = None,
        modulus_basis: ModulusBasis = "Q",
        polynomial_domain: Domain = "ntt",
        device: torch.device | str | None = None,
    ) -> CompressedPlaintext | Plaintext:
        basis = e._basis(basis)
        shape = torch.as_tensor(message).shape or (1,)
        if shape[-1] == e.num_slots:
            return prepare(
                encode(message, basis=basis, scale=scale),
                modulus_basis=modulus_basis,
                polynomial_domain=polynomial_domain,
            )
        ids = e._rns_layout.prime_ids(basis, include_p=modulus_basis == "QP")
        return CompressedPlaintext(
            data=empty((*shape[:-1], len(ids), 2 * shape[-1])),
            ring_dimension=e.parameters.ring.N,
            compression_layout="contiguous"
            if polynomial_domain == "ntt"
            else "strided_sparse",
            scale=e.parameters.chain.scale(basis) if scale is None else scale,
            polynomial_domain=polynomial_domain,
            modulus_basis=modulus_basis,
            residue_representation="montgomery",
            prime_ids=ids,
            implicit_data=None
            if polynomial_domain == "ntt"
            else empty((*shape[:-1], len(ids))),
        )

    def multiplication(
        plaintext: Plaintext, *, modulus_basis: ModulusBasis = "Q"
    ) -> Plaintext:
        return prepare(plaintext, modulus_basis=modulus_basis, polynomial_domain="ntt")

    e.encode = encode
    e.prepare_plaintext_for_addition = prepare
    e.prepare_plaintext_for_multiplication = multiplication
    e.prepare_compressed_plaintext = compressed

    def declared(
        role: type[RotationKey] | type[RelinearizationKey] | type[ConjugationKey],
        *,
        rotation_step: int | None = None,
        **kwargs: Unpack[KeyOptions],
    ) -> KeySwitchKey:
        return e.declare_key(
            role,
            rotation_step=rotation_step,
            source_basis=kwargs.get("source_basis"),
            digit_prime_ids=kwargs.get("digit_prime_ids"),
            p_prime_ids=kwargs.get("p_prime_ids"),
        )

    def rotation(
        rotation_step: int,
        secret_key: SecretKey | SimpleNamespace,
        **kwargs: Unpack[KeyOptions],
    ) -> RotationKey:
        return cast(
            RotationKey, declared(RotationKey, rotation_step=rotation_step, **kwargs)
        )

    def relinearization(
        secret_key: SecretKey | SimpleNamespace, **kwargs: Unpack[KeyOptions]
    ) -> RelinearizationKey:
        return cast(RelinearizationKey, declared(RelinearizationKey, **kwargs))

    def conjugation(
        secret_key: SecretKey | SimpleNamespace, **kwargs: Unpack[KeyOptions]
    ) -> ConjugationKey:
        return cast(ConjugationKey, declared(ConjugationKey, **kwargs))

    e.create_rotation_key = rotation
    e.create_relinearization_key = relinearization
    e.create_conjugation_key = conjugation
    low, high = encapsulation_parameters(
        e.parameters,
        e.parameters.chain[0],
        **_auxiliary_moduli(e.parameters, e.parameters.chain[0]),
    )
    directions: tuple[Literal["to_intermediate", "to_source"], ...] = (
        "to_intermediate",
        "to_source",
    )
    for direction, parameters in zip(directions, (low, high)):
        digits = (
            None if direction == "to_intermediate" else (parameters.chain.prime_ids,)
        )
        key = Engine(parameters=parameters).declare_key(
            RelinearizationKey, digit_prime_ids=digits
        )
        e.keys.add(
            EncapsulationKey(
                **{f.name: getattr(key, f.name) for f in fields(key)},
                direction=direction,
            )
        )
    return SimpleNamespace(device=torch.device("meta"))
