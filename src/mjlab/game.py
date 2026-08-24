"""Deterministic round simulator and invariant checks.

The first executable slice implements dealing, automatic start wins, ordinary
draw/discard play, self-draw/discard wins, physical birds, haidi offers, dealer
rotation and hash-linked logs. Claim actions are represented by the public
action API and are added to this state machine without changing event format.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from mjlab.actions import Action, ActionKind
from mjlab.events import Event, state_hash
from mjlab.observation import PlayerObservation
from mjlab.rules.hands import HandResult, evaluate_hand, start_wins, waiting_tiles
from mjlab.rules.scoring import normal_score, special_score
from mjlab.tiles import TILE_COUNT, fresh_wall, rank, tile_name, tile_type


@dataclass(slots=True)
class RoundState:
    seed: int
    dealer: int
    match_round_index: int = 0
    wall: list[int] = field(default_factory=list)
    hands: list[list[int]] = field(default_factory=lambda: [[], [], [], []])
    discards: list[list[int]] = field(default_factory=lambda: [[], [], [], []])
    melds: list[list[list[int]]] = field(default_factory=lambda: [[], [], [], []])
    match_scores: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    scores: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    current: int = 0
    winner: int | None = None
    end_reason: str | None = None
    physical_birds: list[int] = field(default_factory=list)
    reported_fours: list[set[int]] = field(default_factory=lambda: [set(), set(), set(), set()])
    passed_win_categories: list[set[str]] = field(default_factory=lambda: [set(), set(), set(), set()])
    last_drawn: list[int | None] = field(default_factory=lambda: [None, None, None, None])
    open_gang_tiles: list[int] = field(default_factory=list)
    invalid_tiles: list[int] = field(default_factory=list)
    active_displays: list[set[int]] = field(default_factory=lambda: [set(), set(), set(), set()])

    def public_snapshot(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "dealer": self.dealer,
            "wall_remaining": len(self.wall),
            "hand_sizes": [len(hand) for hand in self.hands],
            "hands": [sorted(hand) for hand in self.hands],
            "discards": [list(pile) for pile in self.discards],
            "melds": [[list(meld) for meld in seat] for seat in self.melds],
            "scores": [
                total + delta for total, delta in zip(self.match_scores, self.scores, strict=True)
            ],
            "current": self.current,
            "winner": self.winner,
            "end_reason": self.end_reason,
            "birds": list(self.physical_birds),
            "reported_fours": [sorted(values) for values in self.reported_fours],
            "passed_win_categories": [sorted(values) for values in self.passed_win_categories],
            "last_drawn": list(self.last_drawn),
            "open_gang_tiles": list(self.open_gang_tiles),
            "invalid_tiles": list(self.invalid_tiles),
            "active_displays": [sorted(values) for values in self.active_displays],
        }

    def audit_tiles(self) -> None:
        locations = [tile_id for hand in self.hands for tile_id in hand]
        locations += [tile_id for pile in self.discards for tile_id in pile]
        locations += [tile_id for seat in self.melds for meld in seat for tile_id in meld]
        locations += self.wall + self.physical_birds + self.open_gang_tiles + self.invalid_tiles
        if len(locations) != TILE_COUNT or len(set(locations)) != TILE_COUNT:
            raise AssertionError(f"tile conservation failed: {len(locations)} tiles, {len(set(locations))} unique")
        if sum(self.scores) != 0:
            raise AssertionError(f"score conservation failed: {self.scores}")
        if sum(self.match_scores) != 0:
            raise AssertionError(f"match score conservation failed: {self.match_scores}")

    def observation(self, seat: int, legal_actions: tuple[Action, ...] = ()) -> PlayerObservation:
        if not 0 <= seat < 4:
            raise ValueError(f"invalid seat: {seat}")
        return PlayerObservation(
            seat=seat,
            hand=tuple(sorted(tile_type(tile_id) for tile_id in self.hands[seat])),
            hand_sizes=tuple(len(hand) for hand in self.hands),  # type: ignore[arg-type]
            discards=tuple(tuple(tile_type(tile_id) for tile_id in pile) for pile in self.discards),
            melds=tuple(
                tuple(tuple(tile_type(tile_id) for tile_id in meld) for meld in seat_melds)
                for seat_melds in self.melds
            ),
            reported_fours=tuple(tuple(sorted(values)) for values in self.reported_fours),
            active_displays=tuple(tuple(sorted(values)) for values in self.active_displays),
            scores=tuple(
                total + delta for total, delta in zip(self.match_scores, self.scores, strict=True)
            ),  # type: ignore[arg-type]
            dealer=self.dealer,
            current=self.current,
            wall_remaining=len(self.wall),
            legal_actions=legal_actions,
        )


class RandomLegalPolicy:
    """A deterministic-under-seed policy used for environment validation."""

    def choose_discard(self, state: RoundState, seat: int, rng: random.Random) -> Action:
        choices = sorted({tile_type(tile_id) for tile_id in state.hands[seat]})
        return Action(ActionKind.DISCARD, rng.choice(choices))

    def take_haidi(self, state: RoundState, seat: int, rng: random.Random) -> bool:
        del state, seat
        return rng.random() < 0.75

    def choose_haidi(self, state: RoundState, seat: int, rng: random.Random) -> Action:
        kind = ActionKind.TAKE_HAIDI if self.take_haidi(state, seat, rng) else ActionKind.PASS_HAIDI
        return Action(kind)

    def choose_claim(
        self,
        state: RoundState,
        seat: int,
        actions: tuple[Action, ...],
        rng: random.Random,
    ) -> Action:
        del state, seat
        non_pass = [action for action in actions if action.kind is not ActionKind.PASS]
        if non_pass and rng.random() < 0.35:
            return rng.choice(non_pass)
        return Action(ActionKind.PASS)

    def choose_self_action(
        self,
        state: RoundState,
        seat: int,
        actions: tuple[Action, ...],
        rng: random.Random,
    ) -> Action | None:
        del state, seat
        specials = [
            action
            for action in actions
            if action.kind in (ActionKind.DECLARE_MID_FOUR, ActionKind.GANG, ActionKind.BUZHANG)
        ]
        return rng.choice(specials) if specials and rng.random() < 0.2 else None

    def accept_discard_win(self, state: RoundState, seat: int, result: HandResult, rng: random.Random) -> bool:
        del state, seat, result, rng
        return True


class RoundEngine:
    def __init__(self, seed: int, dealer: int | None = None, *, record_events: bool = True) -> None:
        self.rng = random.Random(seed)
        self.state = RoundState(seed=seed, dealer=self.rng.randrange(4) if dealer is None else dealer)
        self.state.current = self.state.dealer
        self.events: list[Event] = []
        self.record_events = record_events

    def _emit(self, kind: str, actor: int | None, payload: dict[str, object], before: str) -> None:
        if not self.record_events:
            return
        payload = {**payload, "debug_state": self.state.public_snapshot()}
        after = state_hash(self.state.public_snapshot())
        self.events.append(Event(len(self.events), kind, actor, payload, before, after))

    def _mutate(self, kind: str, actor: int | None, payload: dict[str, object], operation) -> None:
        before = state_hash(self.state.public_snapshot()) if self.record_events else ""
        operation()
        if self.record_events:
            self.state.audit_tiles()
        self._emit(kind, actor, payload, before)

    def deal(self) -> None:
        wall = fresh_wall()
        self.rng.shuffle(wall)
        self.state.wall = wall
        for _ in range(13):
            for seat in range(4):
                self.state.hands[seat].append(self.state.wall.pop(0))
        self.state.hands[self.state.dealer].append(self.state.wall.pop(0))
        self.state.audit_tiles()
        if self.record_events:
            snapshot_hash = state_hash(self.state.public_snapshot())
            self.events.append(Event(0, "deal", None, {"dealer": self.state.dealer, "seed": self.state.seed, "debug_state": self.state.public_snapshot()}, "", snapshot_hash))
        self._settle_start_wins()

    def _dice_birds(self, winner: int) -> tuple[list[int], tuple[int, int, int, int]]:
        dice = [self.rng.randint(1, 6), self.rng.randint(1, 6)]
        birds = [0, 0, 0, 0]
        for value in dice:
            if value in (1, 5):
                for seat in range(4):
                    if seat != winner:
                        birds[seat] += 1
            else:
                offset = {2: 1, 6: 1, 3: 2, 4: 3}[value]
                birds[(winner + offset) % 4] += 1
        return dice, tuple(birds)  # type: ignore[return-value]

    def _settle_start_wins(self) -> None:
        for seat in range(4):
            tiles = [tile_type(tile_id) for tile_id in self.state.hands[seat]]
            for category in start_wins(tiles):
                before = state_hash(self.state.public_snapshot())
                if category == "起手四喜":
                    for tile, amount in enumerate(tiles.count(value) for value in range(27)):
                        if amount == 4:
                            self.state.reported_fours[seat].add(tile)
                            self.state.active_displays[seat].add(tile)
                dice, birds = self._dice_birds(seat)
                delta = special_score(seat, birds)
                self.state.scores = [value + change for value, change in zip(self.state.scores, delta, strict=True)]
                self.state.audit_tiles()
                self._emit(
                    "declare_start_win",
                    seat,
                    {"category": category, "dice": dice, "bird_counts": birds, "score_delta": delta},
                    before,
                )

    def _declare_mid_four(self, seat: int, tile: int) -> None:
        hand_types = [tile_type(tile_id) for tile_id in self.state.hands[seat]]
        if hand_types.count(tile) != 4 or tile in self.state.reported_fours[seat]:
            raise ValueError(f"illegal mid-four declaration: seat={seat} tile={tile}")
        dice, birds = self._dice_birds(seat)
        delta = special_score(seat, birds)
        before = state_hash(self.state.public_snapshot()) if self.record_events else ""
        self.state.reported_fours[seat].add(tile)
        self.state.active_displays[seat].add(tile)
        self.state.scores = [value + change for value, change in zip(self.state.scores, delta, strict=True)]
        self.state.audit_tiles()
        self._emit(
            "declare_mid_four",
            seat,
            {"tile": tile, "dice": dice, "bird_counts": birds, "score_delta": delta},
            before,
        )

    def legal_actions(self, seat: int, drawn: bool) -> tuple[Action, ...]:
        hand_types = [tile_type(tile_id) for tile_id in self.state.hands[seat]]
        result = evaluate_hand(hand_types, open_melds=self._meld_types(seat))
        actions: list[Action] = []
        if result.is_win:
            actions.append(Action(ActionKind.HU, source="self_draw" if drawn else "discard"))
        if drawn:
            for tile in sorted(set(hand_types)):
                if hand_types.count(tile) == 4 and tile not in self.state.reported_fours[seat]:
                    actions.append(Action(ActionKind.DECLARE_MID_FOUR, tile))
            actions.extend(self._self_quad_actions(seat))
            actions.extend(Action(ActionKind.DISCARD, tile) for tile in sorted(set(hand_types)))
        return tuple(actions)

    def _meld_types(self, seat: int) -> list[list[int]]:
        return [[tile_type(tile_id) for tile_id in meld] for meld in self.state.melds[seat]]

    def _draw(self, seat: int, *, haidi: bool = False) -> int:
        before = state_hash(self.state.public_snapshot())
        tile_id = self.state.wall.pop(0)
        self.state.hands[seat].append(tile_id)
        self.state.current = seat
        self.state.last_drawn[seat] = tile_id
        self.state.passed_win_categories[seat].clear()
        self.state.audit_tiles()
        self._emit("draw", seat, {"tile": tile_type(tile_id), "haidi": haidi}, before)
        return tile_id

    def _discard(self, seat: int, tile: int, decision: dict[str, object] | None = None) -> int:
        tile_id = next(value for value in self.state.hands[seat] if tile_type(value) == tile)
        before = state_hash(self.state.public_snapshot())
        self.state.hands[seat].remove(tile_id)
        self.state.discards[seat].append(tile_id)
        self.state.last_drawn[seat] = None
        self.state.audit_tiles()
        payload: dict[str, object] = {"tile": tile, "name": tile_name(tile)}
        if decision is not None:
            payload["decision"] = decision
        self._emit("discard", seat, payload, before)
        if self.state.active_displays[seat]:
            before = state_hash(self.state.public_snapshot())
            hidden = sorted(self.state.active_displays[seat])
            self.state.active_displays[seat].clear()
            self._emit("hide_display", seat, {"tiles": hidden}, before)
        return tile_id

    def _response_actions(self, seat: int, discarder: int, discarded_type: int) -> tuple[Action, ...]:
        hand_types = [tile_type(tile_id) for tile_id in self.state.hands[seat]]
        actions = [Action(ActionKind.PASS)]
        amount = hand_types.count(discarded_type)
        if amount >= 3:
            kind = (
                ActionKind.GANG
                if waiting_tiles(hand_types, open_melds=self._meld_types(seat))
                else ActionKind.BUZHANG
            )
            actions.append(Action(kind, discarded_type, source="discard"))
        if amount >= 2:
            actions.append(Action(ActionKind.PENG, discarded_type, source="discard"))
        if seat == (discarder + 1) % 4:
            for start in range(max(0, discarded_type - 2), min(24, discarded_type) + 1):
                sequence = (start, start + 1, start + 2)
                if discarded_type in sequence and start // 9 == (start + 2) // 9:
                    required = list(sequence)
                    required.remove(discarded_type)
                    if all(hand_types.count(tile) >= required.count(tile) for tile in set(required)):
                        actions.append(Action(ActionKind.CHI, discarded_type, sequence, "discard"))
        return tuple(actions)

    def _take_hand_tile(self, seat: int, wanted: int) -> int:
        tile_id = next(value for value in self.state.hands[seat] if tile_type(value) == wanted)
        self.state.hands[seat].remove(tile_id)
        return tile_id

    def _apply_claim(self, seat: int, discarder: int, discarded_id: int, action: Action) -> None:
        before = state_hash(self.state.public_snapshot())
        if self.state.discards[discarder][-1] != discarded_id:
            raise AssertionError("claimed tile is not the latest discard")
        self.state.discards[discarder].pop()
        meld = [discarded_id]
        if action.kind is ActionKind.CHI:
            if action.sequence is None:
                raise ValueError("chi needs a sequence")
            required = list(action.sequence)
            required.remove(tile_type(discarded_id))
            meld.extend(self._take_hand_tile(seat, wanted) for wanted in required)
        elif action.kind is ActionKind.PENG:
            meld.extend(self._take_hand_tile(seat, action.tile) for _ in range(2))  # type: ignore[arg-type]
        elif action.kind in (ActionKind.BUZHANG, ActionKind.GANG):
            meld.extend(self._take_hand_tile(seat, action.tile) for _ in range(3))  # type: ignore[arg-type]
        else:
            raise ValueError(f"unsupported claim: {action}")
        self.state.melds[seat].append(meld)
        self.state.current = seat
        self.state.last_drawn[seat] = None
        self.state.passed_win_categories[seat].clear()
        self.state.audit_tiles()
        self._emit(
            action.kind.value,
            seat,
            {"tile": tile_type(discarded_id), "sequence": action.sequence, "from": discarder},
            before,
        )

    def _resolve_claim(
        self,
        policy: RandomLegalPolicy,
        discarder: int,
        discarded_id: int,
    ) -> tuple[int, bool] | None:
        candidates: list[tuple[int, int, Action]] = []
        priority = {ActionKind.GANG: 3, ActionKind.BUZHANG: 3, ActionKind.PENG: 2, ActionKind.CHI: 1}
        for distance in range(1, 4):
            seat = (discarder + distance) % 4
            chosen = policy.choose_claim(
                self.state,
                seat,
                self._response_actions(seat, discarder, tile_type(discarded_id)),
                self.rng,
            )
            if chosen.kind is not ActionKind.PASS:
                candidates.append((priority[chosen.kind], -distance, chosen))
        if not candidates:
            return None
        _, neg_distance, chosen = max(candidates, key=lambda value: (value[0], value[1]))
        seat = (discarder - neg_distance) % 4
        self._apply_claim(seat, discarder, discarded_id, chosen)
        if chosen.kind is ActionKind.BUZHANG and self.state.wall:
            self._draw(seat)
        elif chosen.kind is ActionKind.GANG:
            outcome = self._open_gang(seat, policy)
            return (seat, False) if outcome is None else outcome
        return seat, True

    def _self_quad_actions(self, seat: int) -> tuple[Action, ...]:
        if not self.state.wall:
            return ()
        hand_types = [tile_type(tile_id) for tile_id in self.state.hands[seat]]
        pre_draw = list(hand_types)
        drawn_id = self.state.last_drawn[seat]
        if drawn_id is not None:
            pre_draw.remove(tile_type(drawn_id))
        listened = bool(waiting_tiles(pre_draw, open_melds=self._meld_types(seat)))
        kind = ActionKind.GANG if listened else ActionKind.BUZHANG
        actions: list[Action] = []
        for tile in sorted(set(hand_types)):
            if hand_types.count(tile) == 4:
                actions.append(Action(kind, tile, source="concealed"))
            if hand_types.count(tile) >= 1 and any(
                len(meld) == 3 and len({tile_type(value) for value in meld}) == 1 and tile_type(meld[0]) == tile
                for meld in self.state.melds[seat]
            ):
                actions.append(Action(kind, tile, source="added"))
        return tuple(actions)

    def _rob_added_gang(self, seat: int, tile: int) -> bool:
        winners: list[tuple[int, HandResult]] = []
        for distance in range(1, 4):
            other = (seat + distance) % 4
            candidate = [tile_type(value) for value in self.state.hands[other]] + [tile]
            result = evaluate_hand(candidate, open_melds=self._meld_types(other))
            if result.is_win:
                winners.append((other, self._with_context(result, "抢杠胡")))
        if not winners:
            return False
        before = state_hash(self.state.public_snapshot())
        robbed_id = self._take_hand_tile(seat, tile)
        self.state.invalid_tiles.append(robbed_id)
        self.state.audit_tiles()
        self._emit("rob_gang", seat, {"tile": tile, "winners": [value[0] for value in winners]}, before)
        for index, (winner, result) in enumerate(winners):
            self._finish_win(winner, result, seat, haidi=False, draw_birds=index == 0)
        if len(winners) > 1:
            before = state_hash(self.state.public_snapshot())
            self.state.winner = None
            self.state.end_reason = "multi_discard_hu"
            self._emit("multi_hu_resolved", None, {"winners": [value[0] for value in winners]}, before)
        return True

    def _declare_self_quad(
        self,
        seat: int,
        action: Action,
        policy: RandomLegalPolicy | None = None,
    ) -> tuple[int, bool] | None:
        if action.tile is None:
            raise ValueError("quad action needs a tile")
        before = state_hash(self.state.public_snapshot())
        if action.source == "concealed":
            meld = [self._take_hand_tile(seat, action.tile) for _ in range(4)]
            self.state.melds[seat].append(meld)
        elif action.source == "added":
            if self._rob_added_gang(seat, action.tile):
                return None
            meld = next(
                value
                for value in self.state.melds[seat]
                if len(value) == 3
                and len({tile_type(tile_id) for tile_id in value}) == 1
                and tile_type(value[0]) == action.tile
            )
            meld.append(self._take_hand_tile(seat, action.tile))
        else:
            raise ValueError(f"unknown quad source: {action.source}")
        self.state.last_drawn[seat] = None
        self.state.passed_win_categories[seat].clear()
        self.state.audit_tiles()
        self._emit(action.kind.value, seat, {"tile": action.tile, "source": action.source}, before)
        if action.kind is ActionKind.BUZHANG and self.state.wall:
            self._draw(seat)
            return seat, True
        elif action.kind is ActionKind.GANG:
            return self._open_gang(seat, policy)
        return (seat + 1) % 4, False

    def _take_open_gang_pair(self, seat: int) -> list[int]:
        dice = [self.rng.randint(1, 6), self.rng.randint(1, 6)]
        before = state_hash(self.state.public_snapshot())
        stack = sum(dice)
        if not self.state.wall:
            indices: list[int] = []
        else:
            lower_index = max(0, len(self.state.wall) - stack * 2)
            indices = [lower_index]
            if lower_index + 1 < len(self.state.wall):
                indices.append(lower_index + 1)
        selected = [self.state.wall[index] for index in indices]
        for index in reversed(indices):
            self.state.wall.pop(index)
        self.state.open_gang_tiles.extend(selected)
        self.state.audit_tiles()
        self._emit(
            "open_gang_draw",
            seat,
            {"dice": dice, "stack_from_tail": stack, "tiles": [tile_type(value) for value in selected]},
            before,
        )
        return selected

    def _invalidate_open_gang_tiles(self, seat: int) -> None:
        before = state_hash(self.state.public_snapshot())
        tiles = list(self.state.open_gang_tiles)
        self.state.invalid_tiles.extend(tiles)
        self.state.open_gang_tiles.clear()
        self.state.audit_tiles()
        self._emit(
            "open_gang_invalid",
            seat,
            {"tiles": [tile_type(value) for value in tiles]},
            before,
        )

    def _apply_open_gang_claim(self, seat: int, gang_actor: int, tile_id: int, action: Action) -> None:
        before = state_hash(self.state.public_snapshot())
        self.state.open_gang_tiles.remove(tile_id)
        meld = [tile_id]
        if action.kind is ActionKind.CHI:
            if action.sequence is None:
                raise ValueError("chi needs a sequence")
            required = list(action.sequence)
            required.remove(tile_type(tile_id))
            meld.extend(self._take_hand_tile(seat, wanted) for wanted in required)
        elif action.kind is ActionKind.PENG:
            meld.extend(self._take_hand_tile(seat, action.tile) for _ in range(2))  # type: ignore[arg-type]
        elif action.kind in (ActionKind.GANG, ActionKind.BUZHANG):
            meld.extend(self._take_hand_tile(seat, action.tile) for _ in range(3))  # type: ignore[arg-type]
        else:
            raise ValueError(f"unsupported open gang response: {action}")
        unused = list(self.state.open_gang_tiles)
        self.state.invalid_tiles.extend(unused)
        self.state.open_gang_tiles.clear()
        self.state.melds[seat].append(meld)
        self.state.current = seat
        self.state.passed_win_categories[seat].clear()
        self.state.audit_tiles()
        self._emit(
            action.kind.value,
            seat,
            {
                "tile": tile_type(tile_id),
                "sequence": action.sequence,
                "from": gang_actor,
                "source": "open_gang",
                "invalid_tiles": [tile_type(value) for value in unused],
            },
            before,
        )

    def _open_gang(
        self,
        seat: int,
        policy: RandomLegalPolicy | None = None,
    ) -> tuple[int, bool] | None:
        policy = policy or RandomLegalPolicy()
        opened = self._take_open_gang_pair(seat)
        wins: list[HandResult] = []
        concealed = [tile_type(value) for value in self.state.hands[seat]]
        for tile_id in opened:
            result = evaluate_hand((*concealed, tile_type(tile_id)), open_melds=self._meld_types(seat))
            if result.is_win:
                wins.append(self._with_context(result, "杠上开花"))
        if wins:
            self._invalidate_open_gang_tiles(seat)
            for index, result in enumerate(wins):
                self._finish_win(seat, result, None, haidi=False, draw_birds=index == 0)
            return None
        opponent_wins: list[tuple[int, HandResult]] = []
        for tile_id in opened:
            for distance in range(1, 4):
                other = (seat + distance) % 4
                candidate = [tile_type(value) for value in self.state.hands[other]] + [tile_type(tile_id)]
                result = evaluate_hand(candidate, open_melds=self._meld_types(other))
                if result.is_win:
                    opponent_wins.append((other, self._with_context(result, "杠上炮")))
        if opponent_wins:
            self._invalidate_open_gang_tiles(seat)
            for index, (winner, result) in enumerate(opponent_wins):
                self._finish_win(winner, result, seat, haidi=False, draw_birds=index == 0)
            if len(opponent_wins) > 1:
                before = state_hash(self.state.public_snapshot())
                self.state.winner = None
                self.state.end_reason = "multi_discard_hu"
                self._emit(
                    "multi_hu_resolved",
                    None,
                    {"winners": [winner for winner, _ in opponent_wins], "source": "open_gang"},
                    before,
                )
            return None
        candidates: list[tuple[int, int, int, Action]] = []
        priority = {ActionKind.GANG: 3, ActionKind.BUZHANG: 3, ActionKind.PENG: 2, ActionKind.CHI: 1}
        for tile_id in opened:
            for distance in range(1, 4):
                other = (seat + distance) % 4
                chosen = policy.choose_claim(
                    self.state,
                    other,
                    self._response_actions(other, seat, tile_type(tile_id)),
                    self.rng,
                )
                if chosen.kind is not ActionKind.PASS:
                    candidates.append((priority[chosen.kind], -distance, tile_id, chosen))
        if candidates:
            _, neg_distance, tile_id, chosen = max(candidates, key=lambda value: (value[0], value[1]))
            claimant = (seat - neg_distance) % 4
            self._apply_open_gang_claim(claimant, seat, tile_id, chosen)
            if chosen.kind is ActionKind.BUZHANG and self.state.wall:
                self._draw(claimant)
                return claimant, True
            if chosen.kind is ActionKind.GANG:
                return self._open_gang(claimant, policy)
            return claimant, True
        self._invalidate_open_gang_tiles(seat)
        return (seat + 1) % 4, False

    def _bird_counts(self, winner: int, discarder: int | None) -> tuple[int, int, int, int]:
        birds = [0, 0, 0, 0]
        for bird_id in self.state.physical_birds:
            offset = (rank(tile_type(bird_id)) - 1) % 4
            landing = (winner + offset) % 4
            if discarder is None:
                if landing == winner:
                    for seat in range(4):
                        if seat != winner:
                            birds[seat] += 1
                else:
                    birds[landing] += 1
            elif landing in (winner, discarder):
                birds[discarder] += 1
        return tuple(birds)  # type: ignore[return-value]

    def _finish_win(
        self,
        winner: int,
        result: HandResult,
        discarder: int | None,
        *,
        haidi: bool,
        draw_birds: bool = True,
    ) -> None:
        before = state_hash(self.state.public_snapshot())
        if not haidi and draw_birds:
            for _ in range(min(2, len(self.state.wall))):
                self.state.physical_birds.append(self.state.wall.pop(0))
        bird_counts = self._bird_counts(winner, discarder)
        delta = normal_score(winner, big_count=result.big_count, bird_counts=bird_counts, discarder=discarder)
        self.state.scores = [value + change for value, change in zip(self.state.scores, delta, strict=True)]
        self.state.winner = winner
        self.state.end_reason = "haidi_hu" if haidi else ("self_draw" if discarder is None else "discard_hu")
        self.state.audit_tiles()
        self._emit(
            "hu",
            winner,
            {
                "categories": result.categories,
                "big_count": result.big_count,
                "discarder": discarder,
                "birds": [tile_type(tile) for tile in self.state.physical_birds],
                "bird_counts": bird_counts,
                "score_delta": delta,
            },
            before,
        )

    @staticmethod
    def _with_context(result: HandResult, category: str) -> HandResult:
        if category in result.categories:
            return result
        return HandResult(result.is_win, (*result.categories, category), result.big_count + 1)

    def _check_discard_hu(
        self,
        policy: RandomLegalPolicy,
        discarder: int,
        discarded_id: int,
        *,
        haidi: bool = False,
    ) -> bool:
        discarded_type = tile_type(discarded_id)
        winners: list[tuple[int, HandResult]] = []
        for distance in range(1, 4):
            seat = (discarder + distance) % 4
            candidate = [tile_type(tile_id) for tile_id in self.state.hands[seat]] + [discarded_type]
            result = evaluate_hand(candidate, open_melds=self._meld_types(seat))
            if result.is_win and not set(result.categories).issubset(self.state.passed_win_categories[seat]):
                if haidi:
                    result = self._with_context(result, "海底炮")
                winners.append((seat, result))
        if not winners:
            return False
        if len(winners) == 1:
            seat, result = winners[0]
            if not policy.accept_discard_win(self.state, seat, result, self.rng):
                before = state_hash(self.state.public_snapshot())
                self.state.passed_win_categories[seat].update(result.categories)
                self._emit("pass", seat, {"response": "hu", "categories": result.categories}, before)
                return False
        # All winning players on the same discard are compulsory. This slice
        # records each transfer before ending; the tile remains in discard.
        for index, (winner, result) in enumerate(winners):
            self._finish_win(winner, result, discarder, haidi=haidi, draw_birds=index == 0)
        if len(winners) > 1:
            before = state_hash(self.state.public_snapshot())
            self.state.winner = None
            self.state.end_reason = "multi_discard_hu"
            self._emit("multi_hu_resolved", None, {"winners": [seat for seat, _ in winners]}, before)
        return True

    def play(self, policy: RandomLegalPolicy | None = None, max_turns: int = 400) -> RoundState:
        policy = policy or RandomLegalPolicy()
        if not self.state.wall:
            self.deal()
        seat = self.state.dealer
        dealer_has_extra = True
        pending_reason: str | None = None
        for _ in range(max_turns):
            is_haidi = len(self.state.wall) == 1 and not dealer_has_extra
            if not dealer_has_extra:
                if not self.state.wall:
                    pending_reason = "draw"
                    break
                if is_haidi:
                    taker = None
                    for offset in range(4):
                        offered = (seat + offset) % 4
                        action = policy.choose_haidi(self.state, offered, self.rng)
                        if action.kind not in (ActionKind.TAKE_HAIDI, ActionKind.PASS_HAIDI):
                            raise AssertionError(f"policy selected illegal action at haidi: {action}")
                        take = action.kind is ActionKind.TAKE_HAIDI
                        before = state_hash(self.state.public_snapshot())
                        self._emit("haidi_offer", offered, {"action": action.kind.value, "take": take}, before)
                        if take:
                            taker = offered
                            break
                    if taker is None:
                        pending_reason = "haidi_all_pass"
                        break
                    seat = taker
                self._draw(seat, haidi=is_haidi)
            dealer_has_extra = False
            hand_types = [tile_type(tile_id) for tile_id in self.state.hands[seat]]
            result = evaluate_hand(
                hand_types,
                open_melds=self._meld_types(seat),
                dealer_first_hand=(seat == self.state.dealer and not self.state.discards[seat]),
            )
            if result.is_win:
                if is_haidi:
                    result = self._with_context(result, "海底捞月")
                self._finish_win(seat, result, None, haidi=is_haidi)
                break
            self_actions = self.legal_actions(seat, drawn=True)
            special = policy.choose_self_action(self.state, seat, self_actions, self.rng)
            while special is not None and special.kind is ActionKind.DECLARE_MID_FOUR:
                self._declare_mid_four(seat, special.tile)  # type: ignore[arg-type]
                self_actions = self.legal_actions(seat, drawn=True)
                special = policy.choose_self_action(self.state, seat, self_actions, self.rng)
            if special is not None:
                outcome = self._declare_self_quad(seat, special, policy)
                if self.state.end_reason is not None:
                    break
                if outcome is None:
                    break
                seat, dealer_has_extra = outcome
                continue
            action = policy.choose_discard(self.state, seat, self.rng)
            if action not in self.legal_actions(seat, drawn=True):
                raise AssertionError(f"policy selected illegal action: {action}")
            decisions = getattr(policy, "last_decisions", {})
            decision = decisions.get(seat) if isinstance(decisions, dict) else None
            discarded_id = self._discard(seat, action.tile, decision)  # type: ignore[arg-type]
            if self._check_discard_hu(policy, seat, discarded_id, haidi=is_haidi):
                break
            if is_haidi:
                pending_reason = "draw"
                break
            claim = self._resolve_claim(policy, seat, discarded_id)
            if claim is not None:
                if self.state.end_reason is not None:
                    break
                seat, dealer_has_extra = claim
                continue
            seat = (seat + 1) % 4
        else:
            raise RuntimeError("round exceeded maximum turns")
        before = state_hash(self.state.public_snapshot())
        if self.state.end_reason is None:
            self.state.end_reason = pending_reason or "draw"
        self.state.audit_tiles()
        self._emit("round_end", None, {"reason": self.state.end_reason, "scores": self.state.scores}, before)
        return self.state

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for event in self.events:
                stream.write(json.dumps(event.as_dict(), ensure_ascii=False) + "\n")


@dataclass(slots=True)
class MatchResult:
    seed: int
    rounds: list[RoundState]
    scores: list[int]
    dealers: list[int]


class MatchEngine:
    """An eight-round match with deterministic dealer continuation rules."""

    def __init__(self, seed: int, rounds: int = 8, *, record_events: bool = True) -> None:
        if rounds <= 0:
            raise ValueError("match needs at least one round")
        self.seed = seed
        self.round_count = rounds
        self.rng = random.Random(seed)
        self.engines: list[RoundEngine] = []
        self.record_events = record_events

    def play(self, policy: RandomLegalPolicy | None = None) -> MatchResult:
        dealer = self.rng.randrange(4)
        totals = [0, 0, 0, 0]
        dealers: list[int] = []
        states: list[RoundState] = []
        for round_index in range(self.round_count):
            engine = RoundEngine(self.rng.randrange(2**63), dealer, record_events=self.record_events)
            engine.state.match_scores = totals.copy()
            engine.state.match_round_index = round_index
            state = engine.play(policy)
            totals = [value + change for value, change in zip(totals, state.scores, strict=True)]
            dealers.append(dealer)
            states.append(state)
            self.engines.append(engine)
            if state.end_reason in ("draw", "haidi_all_pass"):
                pass
            elif state.end_reason == "multi_discard_hu":
                hu_events = [event for event in engine.events if event.kind == "hu"]
                # Fast training does not retain debug events.  The first winner
                # is still deterministic and is a safe dealer fallback here.
                dealer = int(hu_events[0].payload["discarder"]) if hu_events else next(
                    index for index, score in enumerate(state.scores) if score < 0
                )
            elif state.winner is not None:
                dealer = state.winner
        if sum(totals) != 0:
            raise AssertionError(f"match score is not zero sum: {totals}")
        return MatchResult(self.seed, states, totals, dealers)
