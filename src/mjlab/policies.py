"""Small policy composition helpers used by evaluation and league play."""

from __future__ import annotations

from mjlab.game import RandomLegalPolicy


class SeatMixturePolicy(RandomLegalPolicy):
    """Dispatch seat-specific decisions through the common environment policy API."""

    def __init__(self, policies: tuple[RandomLegalPolicy, ...]) -> None:
        if len(policies) != 4:
            raise ValueError("four seat policies are required")
        self.policies = policies

    def choose_discard(self, state, seat, rng):
        return self.policies[seat].choose_discard(state, seat, rng)

    def choose_claim(self, state, seat, actions, rng):
        return self.policies[seat].choose_claim(state, seat, actions, rng)

    def choose_self_action(self, state, seat, actions, rng):
        return self.policies[seat].choose_self_action(state, seat, actions, rng)

    def choose_haidi(self, state, seat, rng):
        return self.policies[seat].choose_haidi(state, seat, rng)

    def accept_discard_win(self, state, seat, result, rng):
        return self.policies[seat].accept_discard_win(state, seat, result, rng)
