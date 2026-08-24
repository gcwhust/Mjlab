"""Offline HTML and MP4 replay generation."""

from __future__ import annotations

import html
import json
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from mjlab.events import Event
from mjlab.tiles import tile_name, tile_type

WIDTH, HEIGHT = 1280, 720
BACKGROUND = (19, 86, 63)
PANEL = (15, 54, 43)
WHITE = (245, 245, 235)
GOLD = (242, 190, 66)
TILE_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "tiles"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _tile_label(tile_id: int) -> str:
    return tile_name(tile_type(tile_id))


def _tile_lines(tile_ids: list[int], per_line: int = 10) -> list[str]:
    labels = [_tile_label(value) for value in tile_ids]
    return [" ".join(labels[index : index + per_line]) for index in range(0, len(labels), per_line)] or [""]


@lru_cache(maxsize=256)
def _tile_image(tile: int, width: int, height: int) -> Image.Image:
    return Image.open(TILE_ASSET_DIR / f"{tile:02d}.png").convert("RGB").resize((width, height))


def _paste_tiles(
    target: Image.Image,
    tile_ids: list[int],
    position: tuple[int, int],
    *,
    width: int,
    height: int,
    physical: bool = True,
    group_lengths: list[int] | None = None,
) -> None:
    x, y = position
    group_ends = set()
    if group_lengths:
        total = 0
        for length in group_lengths[:-1]:
            total += length
            group_ends.add(total)
    for index, value in enumerate(tile_ids):
        tile = tile_type(value) if physical else value
        target.paste(_tile_image(tile, width, height), (x, y))
        x += width + 2
        if index + 1 in group_ends:
            x += 5


def _event_summary(event: Event) -> str:
    actor = "-" if event.actor is None else str(event.actor)
    payload = event.payload
    tile = payload.get("name")
    if tile is None and isinstance(payload.get("tile"), int):
        tile = tile_name(payload["tile"])
    source = payload.get("from")
    summaries = {
        "deal": f"发牌｜庄家 玩家 {payload.get('dealer')}",
        "draw": f"玩家 {actor} 摸牌",
        "discard": f"玩家 {actor} 打出 {tile}",
        "chi": f"玩家 {actor} 吃 {tile}（来自玩家 {source}）",
        "peng": f"玩家 {actor} 碰 {tile}（来自玩家 {source}）",
        "gang": f"玩家 {actor} 开杠 {tile}",
        "buzhang": f"玩家 {actor} 补张 {tile}",
        "hu": f"玩家 {actor} 胡牌",
        "pass": f"玩家 {actor} 选择过",
        "haidi_offer": f"询问玩家 {actor} 是否要海底",
        "declare_start_win": f"玩家 {actor} 起手胡：{payload.get('category')}",
        "declare_mid_four": f"玩家 {actor} 申报中途四喜 {tile}",
        "open_gang_draw": f"玩家 {actor} 开杠取双牌",
        "open_gang_invalid": "开杠未用牌作废",
        "round_end": f"本局结束：{payload.get('reason')}",
    }
    return summaries.get(event.kind, f"玩家 {actor}：{event.kind}")


def _event_detail_lines(event: Event) -> list[str]:
    payload = event.payload
    if event.kind == "hu":
        categories = " / ".join(str(value) for value in payload.get("categories", [])) or "-"
        discarder = payload.get("discarder")
        source = "自摸" if discarder is None else f"玩家 {discarder} 点炮"
        delta = payload.get("score_delta", [])
        score_text = "  ".join(f"P{seat}:{value:+}" for seat, value in enumerate(delta))
        return [f"牌型：{categories}", f"来源：{source}", f"分数：{score_text}"]
    if event.kind == "round_end":
        scores = payload.get("scores", [])
        score_text = "  ".join(f"P{seat}:{value:+}" for seat, value in enumerate(scores))
        return [f"结束原因：{payload.get('reason')}", f"最终分数：{score_text}"]
    detail = json.dumps(
        {key: value for key, value in payload.items() if key != "debug_state"},
        ensure_ascii=False,
    )
    return [detail[index : index + 38] for index in range(0, len(detail), 38)]


def render_event(event: Event, path: Path, observer: int | None = None) -> None:
    state = event.payload["debug_state"]
    if not isinstance(state, dict):
        raise TypeError("event does not contain a debug state")
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font, body_font, tile_font = _font(34), _font(23), _font(19)
    draw.rectangle((20, 20, WIDTH - 20, 80), fill=PANEL)
    draw.text((40, 31), f"Mjlab  Event {event.index:03d}: {event.kind}", fill=GOLD, font=title_font)
    draw.text(
        (850, 38),
        f"Wall {state['wall_remaining']}   Dealer {state['dealer']}   Turn {state['current']}",
        fill=WHITE,
        font=body_font,
    )
    meld_font = _font(15)
    positions = ((440, 525), (860, 270), (440, 80), (20, 270))
    for seat, (x, y) in enumerate(positions):
        hand = state["hands"][seat]
        shown = observer is None or observer == seat
        color = GOLD if event.actor == seat else WHITE
        panel = Image.new("RGB", (400, 185), PANEL)
        panel_draw = ImageDraw.Draw(panel)
        panel_draw.text((12, 8), f"Seat {seat}  Score {state['scores'][seat]}", fill=color, font=body_font)
        if shown:
            _paste_tiles(panel, hand, (12, 38), width=24, height=36)
        else:
            panel_draw.text((12, 43), f"[{len(hand)} hidden tiles]", fill=WHITE, font=meld_font)
        panel_draw.text((12, 79), "Melds", fill=GOLD, font=meld_font)
        melds = state["melds"][seat]
        meld_tiles = [tile for meld in melds for tile in meld]
        _paste_tiles(
            panel,
            meld_tiles,
            (67, 78),
            width=18,
            height=27,
            group_lengths=[len(meld) for meld in melds],
        )
        panel_draw.text((12, 115), "River", fill=(190, 210, 200), font=meld_font)
        _paste_tiles(panel, state["discards"][seat][-18:], (57, 111), width=17, height=26)
        image.paste(panel, (x, y))
    event_panel = Image.new("RGB", (390, 185), (8, 42, 33))
    event_draw = ImageDraw.Draw(event_panel)
    event_draw.text((16, 14), _event_summary(event), fill=GOLD, font=body_font)
    event_tile = event.payload.get("name")
    if event_tile is None and isinstance(event.payload.get("tile"), int):
        event_tile = tile_name(event.payload["tile"])
    if event_tile:
        tile_value = event.payload.get("tile")
        if isinstance(tile_value, int):
            decision = event.payload.get("decision")
            tile_x = 285 if isinstance(decision, dict) else 158
            tile_width = 60 if isinstance(decision, dict) else 74
            tile_height = 90 if isinstance(decision, dict) else 105
            _paste_tiles(
                event_panel,
                [tile_value],
                (tile_x, 52),
                width=tile_width,
                height=tile_height,
                physical=False,
            )
            if isinstance(decision, dict):
                event_draw.text((16, 55), f"向听：{decision.get('shanten')}", fill=WHITE, font=_font(18))
                event_draw.text((16, 81), f"有效进张：{decision.get('ukeire')}", fill=WHITE, font=_font(18))
                effective = decision.get("effective_tile_ids", [])
                if isinstance(effective, list):
                    _paste_tiles(
                        event_panel,
                        effective[:8],
                        (16, 105),
                        width=17,
                        height=26,
                        physical=False,
                    )
                candidates = decision.get("candidates", [])
                if isinstance(candidates, list):
                    event_draw.text((165, 55), "候选", fill=(190, 210, 200), font=_font(15))
                    for rank_index, candidate in enumerate(candidates[:3]):
                        if not isinstance(candidate, dict):
                            continue
                        candidate_tile = candidate.get("discard_tile_id")
                        if isinstance(candidate_tile, int):
                            x = 165 + rank_index * 37
                            _paste_tiles(
                                event_panel,
                                [candidate_tile],
                                (x, 77),
                                width=22,
                                height=33,
                                physical=False,
                            )
                            event_draw.text(
                                (x - 2, 112),
                                f"{candidate.get('score', 0):.0f}",
                                fill=WHITE,
                                font=_font(12),
                            )
                event_draw.text((16, 134), f"危险度：{decision.get('danger')}", fill=WHITE, font=_font(16))
    else:
        lines = _event_detail_lines(event)
        for index, line in enumerate(lines[:3]):
            event_draw.text((16, 58 + index * 25), line, fill=WHITE, font=tile_font)
    event_draw.text((16, 158), f"事件 {event.index:03d} / {event.kind}", fill=(160, 185, 175), font=_font(15))
    image.paste(event_panel, (445, 270))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def write_video(events: list[Event], path: Path, seconds_per_event: float = 0.45) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mjlab-replay-") as temporary:
        frame_dir = Path(temporary)
        frames_per_event = max(1, round(10 * seconds_per_event))
        frame_index = 0
        for event in events:
            still = frame_dir / f"still-{event.index:04d}.png"
            render_event(event, still)
            for _ in range(frames_per_event):
                target = frame_dir / f"frame-{frame_index:06d}.png"
                target.hardlink_to(still)
                frame_index += 1
        command = [
            "ffmpeg",
            "-y",
            "-framerate",
            "10",
            "-i",
            str(frame_dir / "frame-%06d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def write_html(events: list[Event], path: Path) -> None:
    encoded = json.dumps([event.as_dict() for event in events], ensure_ascii=False).replace("</", "<\\/")
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Mjlab Replay</title>
<style>body{{font:16px system-ui;background:#123f32;color:#f7f4df;margin:0}}main{{max-width:1100px;margin:auto;padding:24px}}button,input{{font-size:16px;margin:4px;padding:8px}}pre{{white-space:pre-wrap;background:#092b22;padding:18px;border-radius:10px}}.tile{{width:28px;height:42px;object-fit:cover;margin:2px;vertical-align:middle}}.meld{{margin-right:9px}}.river{{width:24px;height:36px}}</style></head>
<body><main><h1>Mjlab 完整牌局回放</h1><div><button onclick="step(-1)">上一步</button><button onclick="step(1)">下一步</button><button onclick="toggle()">自动播放</button><input id="slider" type="range" min="0" value="0" oninput="show(+this.value)"><span id="counter"></span></div><h2 id="title"></h2><div id="board"></div><pre id="detail"></pre></main>
<script>const events={encoded};let i=0,t=null;slider.max=events.length-1;function img(id,cls='tile'){{const x=Math.floor(id/4);return `<img class="${{cls}}" src="../../assets/tiles/${{String(x).padStart(2,'0')}}.png">`}}function show(n){{i=Math.max(0,Math.min(events.length-1,n));slider.value=i;const e=events[i],s=e.payload.debug_state;title.textContent=`事件 ${{e.index}}：${{e.kind}}（玩家 ${{e.actor??'-'}}）`;counter.textContent=`${{i+1}} / ${{events.length}}`;board.innerHTML=s.hands.map((h,p)=>`<h3>玩家 ${{p}}｜分数 ${{s.scores[p]}}</h3><div>手牌：${{h.map(x=>img(x)).join('')}}</div><div>Melds：${{s.melds[p].map(m=>m.map(x=>img(x,'tile meld')).join('')).join('')}}</div><div>River：${{s.discards[p].map(x=>img(x,'tile river')).join('')}}</div>`).join('');const p={{...e.payload}};delete p.debug_state;detail.textContent=JSON.stringify(p,null,2)}}function step(d){{show(i+d)}}function toggle(){{if(t){{clearInterval(t);t=null}}else t=setInterval(()=>{{if(i>=events.length-1){{clearInterval(t);t=null}}else show(i+1)}},600)}}show(0);</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html.unescape(document), encoding="utf-8")
