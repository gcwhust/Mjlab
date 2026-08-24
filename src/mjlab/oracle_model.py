"""Actor-critic model and checkpoint policy for pure Oracle Learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mjlab.actions import Action, ActionKind
from mjlab.full_policy import (
    ACTION_SIZE,
    MAX_WALL_TILES,
    ORACLE_WALL_PADDING,
    PUBLIC_OBSERVATION_SIZE,
    action_index,
    encode_oracle_compact,
    encode_public_state,
    legal_mask,
)
from mjlab.game import RandomLegalPolicy, RoundState
from mjlab.tiles import tile_type


def make_oracle_model(hidden_size: int, device, *, wall_encoder: str = "gru"):
    import torch
    from torch import nn

    tile_embedding_size = 24

    class OracleActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.public_encoder = nn.Sequential(
                nn.Linear(PUBLIC_OBSERVATION_SIZE, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
            self.hands_encoder = nn.Sequential(nn.Linear(81, hidden_size // 2), nn.ReLU())
            self.wall_counts_encoder = nn.Sequential(
                nn.Linear(27, hidden_size // 4), nn.ReLU()
            )
            self.wall_encoder_kind = wall_encoder
            self.wall_tile_embedding = nn.Embedding(28, tile_embedding_size, padding_idx=ORACLE_WALL_PADDING)
            if wall_encoder == "gru":
                self.wall_sequence = nn.GRU(tile_embedding_size, hidden_size // 2, batch_first=True)
            elif wall_encoder == "conv":
                self.wall_sequence = nn.Sequential(
                    nn.Conv1d(tile_embedding_size, hidden_size // 2, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(hidden_size // 2, hidden_size // 2, kernel_size=3, padding=1),
                    nn.ReLU(),
                )
            else:
                raise ValueError("wall_encoder must be 'gru' or 'conv'")
            fusion_size = hidden_size + hidden_size // 2 + hidden_size // 4 + hidden_size // 2 + 3
            self.fusion = nn.Sequential(
                nn.Linear(fusion_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
            )
            self.policy = nn.Linear(hidden_size, ACTION_SIZE)
            self.value = nn.Linear(hidden_size, 1)

        def forward(self, public, opponent_counts, wall_counts, wall_order, presence):
            hands = opponent_counts.reshape(-1, 81).float() / 4.0
            wall_counts = wall_counts.float() / 4.0
            public_hidden = self.public_encoder(public)
            hands_hidden = self.hands_encoder(hands) * presence[:, 0:1]
            counts_hidden = self.wall_counts_encoder(wall_counts) * presence[:, 1:2]
            wall_embedded = self.wall_tile_embedding(wall_order.long())
            if self.wall_encoder_kind == "gru":
                _, wall_hidden = self.wall_sequence(wall_embedded)
                wall_hidden = wall_hidden[-1]
            else:
                encoded = self.wall_sequence(wall_embedded.transpose(1, 2))
                valid = (wall_order != ORACLE_WALL_PADDING).unsqueeze(1)
                wall_hidden = (encoded * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1)
            wall_hidden = wall_hidden * presence[:, 2:3]
            hidden = self.fusion(
                torch.cat(
                    (public_hidden, hands_hidden, counts_hidden, wall_hidden, presence), dim=1
                )
            )
            return self.policy(hidden), self.value(hidden).squeeze(-1)

    return OracleActorCritic().to(device)


class OracleCheckpointPolicy(RandomLegalPolicy):
    """Run a new checkpoint with either privileged or deployable public information."""

    def __init__(self, checkpoint: Path, *, device: str = "cpu", oracle: bool = False) -> None:
        import torch

        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        self.torch = torch
        self.device = torch.device(device)
        self.model = make_oracle_model(
            int(saved["config"]["hidden_size"]), self.device,
            wall_encoder=saved["config"].get("wall_encoder", "gru"),
        )
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.oracle = oracle

    def _choose(self, state: RoundState, seat: int, actions: tuple[Action, ...]) -> Action:
        public = self.torch.from_numpy(encode_public_state(state, seat)).unsqueeze(0).to(self.device)
        if self.oracle:
            opponents, wall_counts, wall_order = encode_oracle_compact(state, seat)
            presence = np.ones(3, dtype=np.float32)
        else:
            opponents = np.zeros((3, 27), dtype=np.uint8)
            wall_counts = np.zeros(27, dtype=np.uint8)
            wall_order = np.full(MAX_WALL_TILES, ORACLE_WALL_PADDING, dtype=np.uint8)
            presence = np.zeros(3, dtype=np.float32)
        opponents_t = self.torch.from_numpy(opponents).unsqueeze(0).to(self.device)
        wall_counts_t = self.torch.from_numpy(wall_counts).unsqueeze(0).to(self.device)
        wall_order_t = self.torch.from_numpy(wall_order).unsqueeze(0).to(self.device)
        available = self.torch.from_numpy(presence).unsqueeze(0).to(self.device)
        mask = self.torch.from_numpy(legal_mask(actions)).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            logits, _ = self.model(public, opponents_t, wall_counts_t, wall_order_t, available)
            index = int(logits.masked_fill(~mask, -1e9).argmax(dim=1).item())
        return next(action for action in actions if action_index(action) == index)

    def choose_discard(self, state, seat, rng):
        del rng
        actions = tuple(
            Action(ActionKind.DISCARD, tile)
            for tile in sorted({tile_type(value) for value in state.hands[seat]})
        )
        return self._choose(state, seat, actions)

    def choose_claim(self, state, seat, actions, rng):
        del rng
        return self._choose(state, seat, actions)

    def choose_self_action(self, state, seat, actions, rng):
        del rng
        specials = tuple(action for action in actions if action.kind is not ActionKind.DISCARD)
        if not specials:
            return None
        chosen = self._choose(state, seat, (*specials, Action(ActionKind.PASS)))
        return None if chosen.kind is ActionKind.PASS else chosen

    def choose_haidi(self, state, seat, rng):
        del rng
        return self._choose(
            state,
            seat,
            (Action(ActionKind.TAKE_HAIDI), Action(ActionKind.PASS_HAIDI)),
        )
