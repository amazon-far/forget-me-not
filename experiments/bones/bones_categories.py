from __future__ import annotations

import math
import re
from typing import Any, List, Mapping, Tuple


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip().lower()


SIT_LIE = re.compile(r"\bsit|lying|lie down|lies down|lay down|getting up|get up|seated|sleep")
FLOOR = re.compile(r"crawl|all fours|hands and knees|kneel|plank|handstand|standing on hands|push.?up|cartwheel|on the floor")
FLOOR_NAME = re.compile(r"(^|_)(crawl\w*|kneel\w*|kneeling|on_all_fours|handstand\w*|cartwheel\w*|plank\w*|push_?ups?|roll|rolls|side_roll|shoulder_roll|crouch_walk_on_hands)(_|$)")
BOX_STEP = re.compile(r"50cm box|climbing box|on a box|sitting on box")
BOX_STEP_NAME = re.compile(r"50cm_box|come_(up|down)|step_(up|down)_box|box_(up|down)")
CARRY_PROPS = re.compile(r"crate|object|item|baby|sandbag|bag|can\b|broom|shovel|mop|hammer|saw|axe|pickaxe|chainsaw|valve|crank|lever|cupboard|fridge"
                         r"|box|ball|bucket|tray|door|plank|bottle|basket|suitcase|luggage|trolley|cart|rope|leash|weight|barbell|dumbbell|tool")
CARRY_TYPE = re.compile(r"object manipulation|pulling|pushing|throwing|carrying|lifting|picking|interacting")
CARRY_NAME = re.compile(r"(^|_)(carry\w*|lift\w*|pick_up|put_down|push\w*|pull\w*|throw\w*|grab\w*|crate|box_lift|shelf|shelves)(_|$)")
FIGHT = re.compile(r"punch|boxing|boxer|combat|dodge|fight|martial|karate|kung.?fu|sword|uppercut|(^|_)jab|parry|melee|slash|scissor_kick|roundhouse|(front|side|high|spin|back)_kick")
FIGHT_TEXT = re.compile(r"\b(punch\w*|boxing|fight\w*|combat|martial|karate|jabs?|uppercuts?|sparring)\b")
DANCE = re.compile(r"danc")
RUN = re.compile(r"jogging|running|sprint")
RUN_NAME = re.compile(r"(^|_)(jog\w*|run|running|sprint\w*)(_|$)")
WALK = re.compile(r"walking|walk\b|strafing|stepping|steps")
WALK_NAME = re.compile(r"(^|_)(walk\w*|strafe\w*|step\w*|sideway\w*|stroll\w*)(_|$)")
TURN = re.compile(r"turning|turn\b|spin|pivot")
TURN_NAME = re.compile(r"(^|_)(turn\w*|spin\w*|pivot\w*|rotate\w*)(_|$)")
JUMP = re.compile(r"jump|(^|_|\b)hop|leap")
JUMP_SPORT = re.compile(r"jump|exercis|flip|(^|_|\b)hop|leap|stretch|warm.?up|squat|lunge|sport|stunt|climb|ladder|stairs|vault|swim")
PIECE = re.compile(r"(^|_)(start|stop|loop|idle)(_|$)")


def categorize(row: Mapping[str, Any], feats: Mapping[str, Any] | None = None) -> Tuple[str, List[str]]:
    name = _text(row.get("move_name"))
    typ = _text(row.get("content_type_of_movement"))
    pos = _text(row.get("content_body_position"))
    props = _text(row.get("content_props"))
    package = _text(row.get("package"))
    category = _text(row.get("category"))
    style = _text(row.get("content_uniform_style")) or "neutral"
    text = " ".join(_text(row.get(k)) for k in ("content_short_description", "content_short_description_2", "content_technical_description", "content_natural_desc_1"))
    feats = feats or {}
    tags = []
    if bool(row.get("is_mirror")):
        tags.append("mirror")
    tags.append("style:" + style.replace(" ", "_"))
    for piece in PIECE.findall(name):
        tags.append("piece:" + piece[1])
    if props:
        tags.append("props")
    if "crouch" in name or "crouch" in pos or "croach" in pos:
        tags.append("crouch")
    yaw_path = abs(float(feats.get("yaw_path_deg", 0.0)))
    if yaw_path > 90.0:
        tags.append("turns")
    speed = float(feats.get("speed_ms", 0.0))
    if speed > 0.0:
        tags.append("speed:" + ("slow" if speed < 0.8 else "medium" if speed < 1.6 else "fast"))

    def done(cat: str) -> Tuple[str, List[str]]:
        return cat, sorted(set(tags))

    # The first rule that matches wins
    if SIT_LIE.search(typ) or SIT_LIE.search(pos) or re.search(r"(^|_)(sit\w*|lying|lie|lay)(_|$)", name):
        return done("sit_lie")
    if FLOOR.search(typ) or FLOOR.search(pos) or FLOOR_NAME.search(name):
        return done("floor")
    if BOX_STEP.search(props) or BOX_STEP.search(typ) or BOX_STEP.search(pos) or BOX_STEP_NAME.search(name):
        return done("box_step")
    if (props and CARRY_PROPS.search(props)) or CARRY_TYPE.search(typ) or CARRY_NAME.search(name) or package == "interactions" and category == "object manipulation":
        return done("carry")
    if package == "dances" or category == "dancing" or DANCE.search(typ) or DANCE.search(name):
        return done("dance")
    if FIGHT.search(name) or re.search(r"fighting|boxing|combat", typ) or category == "martial arts" or FIGHT_TEXT.search(text):
        return done("fight")
    if RUN.search(typ) or RUN_NAME.search(name):
        return done("run_jog")
    direction = feats.get("dir", "none")
    if WALK.search(typ) or WALK_NAME.search(name):
        if direction == "none":
            # A walk that barely moves takes its direction from the angle code in its name
            direction = "backward" if re.search(r"_(360|000)(_|$)", name) else ("sideways" if re.search(r"_(090|270)(_|$)|sideway", name) else "forward")
        return done({"forward": "walk_forward", "backward": "walk_backward", "sideways": "walk_sideways"}[direction])
    if JUMP.search(typ) or JUMP.search(name):
        return done("jump_sport")
    if TURN.search(typ) or TURN_NAME.search(name):
        return done("turn")
    if JUMP_SPORT.search(typ) or JUMP_SPORT.search(name) or package == "sport" or category in ("stunts", "sports"):
        return done("jump_sport")
    return done("everyday")
