"""Cut a hoi_gen clip into Text2HOI rows (text-labelled segments), like ARCTIC's description.txt segments.

numpy only. hoi_gen stores one phase label per frame and hand, e.g.
    "left:hold:l_base|right:articulate:r_arm:elbow_hinge"     (hand:type:grasp[:joint], "rest" = no phase)
with the types reach, hold, articulate, move and release. ARCTIC's segments are short actions (median 30 frames,
20 at least) with a verb (grasp, open, close, lift, place, ...) and the hands doing it. The mapping:

  * reach              -> "grasp"                       (the hand goes to its grip and takes it)
  * articulate         -> a verb of the object's interaction (catalog primary_interaction, INTERACTION_VERBS),
                          with a direction for open/close-like interactions (articulate_verb): the spec's phase
                          note when it says so (open/unfold/spread... or close/shut/fold/squeeze...), otherwise
                          two geometric rules that must agree (the moving part ends farther from the static part;
                          the joint moves away from its most closed pose), otherwise "adjust"
  * move               -> "lift" / "place" / "move"     (by the object's own motion: up, down, sideways)
  * hold, release      -> no row (ARCTIC has no such segments)

One event per run of a type; the runs of the two hands of the same type that overlap become one event done by both
hands. Hands of a row, as in ARCTIC (which lists the same frames under both / left / right hands):
  * both hands act                    -> rows "both hands", "left hand", "right hand"
  * one hand acts, the other is held  -> rows "both hands" and the acting hand
    (attached in at least half of the event's frames)
  * one hand acts, the other is free  -> a row for the acting hand
A row whose hands make no contact with the object (Text2HOI's 2 cm rule) is dropped later, by the converter.
"""
import re

import numpy as np

MIN_FRAMES = 20          # ARCTIC rows shorter than this are skipped (preprocessing_arctic.py)
MIN_ARTICULATION = np.radians(5)   # an articulate event must turn the joint by at least this much
MIN_MOVE = 0.02          # m: a move event must move the object at least this much (net or farthest point)
ATTACHED = 2             # hoi_gen hand_state: 0 free, 1 approaching, 2 attached, 3 releasing
HELD_FRAC = 0.5          # the other hand counts as holding when attached in at least this share of the frames
HANDS = ("left", "right")

# catalog primary_interaction -> (verb moving away from the closed pose, verb moving back), or one verb for both
INTERACTION_VERBS = {
    "hinge_open": ("open", "close"),
    "drawer_slide": ("open", "close"),
    "fold": ("unfold", "fold"),
    "pivot_squeeze": ("open", "squeeze"),
    "pull_lever": ("pull", "push"),
    "slide_extend": ("extend", "retract"),
    "trigger": ("pull", "release"),
    "press_button": ("press", "release"),
    "plunge_pump": ("press", "release"),
    "flip_switch": ("flip", "flip"),
    "adjust_pose": ("adjust", "adjust"),
    "twist_cap": ("twist", "twist"),
    "spin": ("spin", "spin"),
    "turn_knob": ("turn", "turn"),
    "crank": ("crank", "crank"),
}

# verb -> (present participle, third person, passive), the forms preprocessing_arctic.preprocessing_text uses
VERB_FORMS = {
    "grasp": ("grasping", "grasps", "is grasped"),
    "open": ("opening", "opens", "is opened"),
    "close": ("closing", "closes", "is closed"),
    "lift": ("lifting", "lifts", "is lifted"),
    "place": ("placing", "places", "is placed"),
    "move": ("moving", "moves", "is moved"),
    "unfold": ("unfolding", "unfolds", "is unfolded"),
    "fold": ("folding", "folds", "is folded"),
    "squeeze": ("squeezing", "squeezes", "is squeezed"),
    "pull": ("pulling", "pulls", "is pulled"),
    "push": ("pushing", "pushes", "is pushed"),
    "extend": ("extending", "extends", "is extended"),
    "retract": ("retracting", "retracts", "is retracted"),
    "press": ("pressing", "presses", "is pressed"),
    "release": ("releasing", "releases", "is released"),
    "flip": ("flipping", "flips", "is flipped"),
    "adjust": ("adjusting", "adjusts", "is adjusted"),
    "twist": ("twisting", "twists", "is twisted"),
    "spin": ("spinning", "spins", "is spun"),
    "turn": ("turning", "turns", "is turned"),
    "crank": ("cranking", "cranks", "is cranked"),
    # ARCTIC's own verbs, for the text of mixed data
    "cut": ("cutting", "cuts", "is cut"),
    "operate": ("operating", "operates", "is operated"),
    "point": ("pointing", "points", "is pointed"),
    "shake": ("shaking", "shakes", "is shaken"),
    "sprinkle": ("sprinkling", "sprinkles", "is sprinkled"),
    "type": ("typing", "types", "is typed"),
}

HAND_TEXT = {(1, 1): "both hands", (1, 0): "left hand", (0, 1): "right hand"}


# ------------------------------------------------------------------ text
def text_key(verb, obj, is_lhand, is_rhand):
    """Same string as lib/utils/proc_arctic.process_text(..., return_key=True)."""
    return f"{verb} {obj} with {HAND_TEXT[(int(bool(is_lhand)), int(bool(is_rhand)))]}.".capitalize()


def text_descriptions(verb, obj, is_lhand, is_rhand):
    """The four sentences preprocessing_arctic.preprocessing_text writes for a key (same order and wording)."""
    hands = HAND_TEXT[(int(bool(is_lhand)), int(bool(is_rhand)))]
    ving, v3, passive = VERB_FORMS[verb]
    t0 = f"{verb} {obj} with {hands}.".capitalize()
    t1 = f"{ving} {obj} with {hands}.".capitalize()
    if hands == "both hands":
        t2 = f"Both hands {verb} {obj}."
    else:
        t2 = f"{hands.capitalize()} {v3} {obj}."
    t3 = f"{obj} {passive} with {hands}.".capitalize()
    return [t0, t1, t2, t3]


# ------------------------------------------------------------------ phases
def parse_phase(label):
    """'left:hold:l_base|right:articulate:r_arm:elbow_hinge' -> {hand: (type, grasp, joint)}."""
    label = str(label)
    out = {}
    if label in ("", "rest"):
        return out
    for part in label.split("|"):
        f = part.split(":")
        out[f[0]] = (f[1], f[2] if len(f) > 2 else "", f[3] if len(f) > 3 else "")
    return out


def runs_of(values):
    """[(start, end, value)] of maximal runs of equal values (end exclusive), None values skipped."""
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            if values[start] is not None:
                out.append((start, i, values[start]))
            start = i
    return out


def hand_runs(phases, hand, ptype):
    """Runs of one phase type for one hand, split where the grasp or joint changes: [(s, e, grasp, joint)]."""
    vals = [(p[hand][1], p[hand][2]) if hand in p and p[hand][0] == ptype else None for p in phases]
    return [(s, e, v[0], v[1]) for s, e, v in runs_of(vals)]


def merge_hands(runs_l, runs_r):
    """Events from the runs of the two hands: overlapping left/right runs become one event of both hands.
    Returns [(s, e, acting)] with acting a tuple of hands, sorted by start."""
    items = [(s, e, "left") for s, e, *_ in runs_l] + [(s, e, "right") for s, e, *_ in runs_r]
    items.sort()
    events = []
    for s, e, h in items:
        if events and s < events[-1][1] and h not in events[-1][2]:
            ps, pe, ph = events[-1]
            events[-1] = (ps, max(pe, e), ph + (h,))
        else:
            events.append((s, e, (h,)))
    return [(s, e, tuple(h for h in HANDS if h in acting)) for s, e, acting in events]


def hand_variants(acting, hand_state, s, e):
    """[(is_lhand, is_rhand)] rows for an event, ARCTIC style (see the module docstring)."""
    if len(acting) == 2:
        return [(1, 1), (1, 0), (0, 1)]
    h = acting[0]
    other = 1 - HANDS.index(h)
    single = (1, 0) if h == "left" else (0, 1)
    held = (np.asarray(hand_state)[s:e, other] == ATTACHED).mean() >= HELD_FRAC
    return [(1, 1), single] if held else [single]


# words of a phase note that say which way a joint goes (only whole words; "back", "up", "down" are ambiguous)
AWAY_WORDS = re.compile(r"\b(open|opens|opening|opened|unfold|unfolds|unfolding|unfolded|spread|spreads|apart|"
                        r"extend|extends|extending|unlatch)\b")
BACK_WORDS = re.compile(r"\b(close|closes|closing|closed|shut|shuts|shutting|fold|folds|folding|folded|squeeze|"
                        r"squeezes|squeezing|together|retract|retracts)\b")
GAP_TOL = 1e-4           # m: smaller changes of the part gap decide nothing


def note_direction(note):
    """'away' / 'back' when the note uses words of one direction only, else None."""
    note = note.lower()
    a, b = bool(AWAY_WORDS.search(note)), bool(BACK_WORDS.search(note))
    return "away" if a and not b else ("back" if b and not a else None)


def articulate_verb(interaction, q, s, e, note="", gap_fn=None, q_closed=None):
    """(verb, rule) of an articulate event, or (None, reason) if the joint turns less than MIN_ARTICULATION.

    q: qpos of the moving joint (unwrapped, radians); gap_fn(qpos) -> mean distance (m) from the moving part's
    template points to the nearest static-part point; q_closed: the qpos of the most closed pose (smallest gap over
    the joint's range, see closed_pose). Direction, first that decides:
      note       the phase note's own words (note_direction)
      geometry   the moving part ends farther from the static part (gap) AND the joint ends farther from q_closed
                 = away; both nearer = back. Measured on the 1,683 events whose notes decide: each rule alone agrees
                 with the note 85-86%, the two together (when they agree, 93% of events) 88%. (The joint limit
                 the clip starts nearest to, BimArt's q_ref, agrees 69%, and 33% on laptops, whose URDF zero is
                 often the upright lid.)
      ambiguous  the two disagree (mostly mid-range moves: "tilt the screen back to a viewing angle") -> "adjust"
    Interactions without a direction (adjust, twist, spin, turn, crank, flip) use one verb.
    """
    seg = q[s:e]
    if seg.max() - seg.min() < MIN_ARTICULATION:
        return None, "the joint does not move"
    away, back = INTERACTION_VERBS[interaction]
    if away == back:
        return away, "single verb"
    d = note_direction(note)
    if d is not None:
        return (away if d == "away" else back), "note"
    if gap_fn is not None and q_closed is not None:
        g0, g1 = gap_fn(seg[0]), gap_fn(seg[-1])
        by_gap = None if abs(g1 - g0) <= GAP_TOL else g1 > g0
        by_closed = abs(seg[-1] - q_closed) > abs(seg[0] - q_closed)
        if by_gap is not None and by_gap == by_closed:
            return (away if by_gap else back), "geometry"
    return "adjust", "ambiguous"


def closed_pose(gap_fn, lower, upper, n=49):
    """qpos in [lower, upper] where the moving part is nearest the static part (mean gap), on an n-point grid."""
    grid = np.linspace(lower, upper, n)
    return float(grid[int(np.argmin([gap_fn(g) for g in grid]))])


def move_verb(obj_trans, s, e):
    """lift / place / move from the object's translation (world, z up, m), or None if it does not move."""
    seg = obj_trans[s:e]
    d = seg[-1] - seg[0]
    far = np.linalg.norm(seg - seg[0], axis=1).max()
    if max(np.linalg.norm(d), far) < MIN_MOVE:
        return None
    dz, dxy = d[2], np.linalg.norm(d[:2])
    if dz > MIN_MOVE and dz >= dxy:
        return "lift"
    if dz < -MIN_MOVE and -dz >= dxy:
        return "place"
    return "move"


def note_for(spec_phases, hand, ptype, s, e, fps):
    """The spec's note of the phase of this hand and type that overlaps [s, e) most (frames), or ''."""
    best, best_ov = "", 0.0
    for p in spec_phases or []:
        if p.get("hand") != hand or p.get("type") != ptype:
            continue
        a, b = p["t"][0] * fps, p["t"][1] * fps
        ov = min(b, e) - max(a, s)
        if ov > best_ov:
            best, best_ov = p.get("note", "") or "", ov
    return best


def clip_events(phases, hand_state, q, obj_trans, interaction, moving_joint, spec_phases=None, fps=30,
                gap_fn=None, q_closed=None):
    """All rows of one clip before the contact check.

    phases: per-frame labels; hand_state: [T, 2]; q: [T] qpos of the moving joint (radians, unwrapped);
    obj_trans: [T, 3] object translation in the output world (z up);
    interaction: catalog primary_interaction; moving_joint: its name (articulate runs of other joints are ignored);
    spec_phases: the spec's phase list (for notes); gap_fn, q_closed: see articulate_verb.
    Returns (rows, skipped): rows are dicts with start, end, phase, acting, verb, rule, is_lhand, is_rhand, note.
    """
    phases = [parse_phase(p) for p in phases]
    rows, skipped = [], []
    for ptype in ("reach", "articulate", "move"):
        per_hand = {}
        for h in HANDS:
            runs = hand_runs(phases, h, ptype)
            if ptype == "articulate":
                other = [r for r in runs if r[3] != moving_joint]
                skipped += [{"start": s, "end": e, "phase": ptype, "acting": [h], "reason": "joint %s does not move" % j}
                            for s, e, _, j in other]
                runs = [r for r in runs if r[3] == moving_joint]
            per_hand[h] = runs
        for s, e, acting in merge_hands(per_hand["left"], per_hand["right"]):
            base = {"start": int(s), "end": int(e), "phase": ptype, "acting": list(acting)}
            if e - s < MIN_FRAMES:
                skipped.append(dict(base, reason="shorter than %d frames" % MIN_FRAMES))
                continue
            note = " / ".join(n for n in (note_for(spec_phases, h, ptype, s, e, fps) for h in acting) if n)
            if ptype == "reach":
                verb, rule = "grasp", "reach"
            elif ptype == "articulate":
                verb, rule = articulate_verb(interaction, q, s, e, note, gap_fn, q_closed)
            else:
                verb = move_verb(obj_trans, s, e)
                rule = "object motion" if verb else "the object does not move"
            if verb is None:
                skipped.append(dict(base, reason=rule))
                continue
            for is_l, is_r in hand_variants(acting, hand_state, s, e):
                rows.append(dict(base, verb=verb, rule=rule, is_lhand=is_l, is_rhand=is_r, note=note))
    rows.sort(key=lambda r: (r["start"], r["end"], -r["is_lhand"] - r["is_rhand"], -r["is_lhand"]))
    return rows, skipped
