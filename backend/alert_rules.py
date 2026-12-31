"""
Live alert rules: a sentence (Hebrew / English) -> a rule, and the rule
evaluated frame by frame on what the pose model and the detectors see.

A rule is one of these kinds:

    object        an object appears in the frame         "alert me if there is a knife"
    hold          a person holds an object               "מישהו מחזיק טלפון"
    raise_object  a person raises an object above the    "תתריעי אם מישהו מרים סכין"
                  shoulder (the hand that held it)
    hands_up      a person raises a hand (hands=1) or     "מישהו מרים יד" / "hands up"
                  both hands (hands=2) above the shoulders
    person        at least N people in the frame         "יותר משני אנשים בחדר"
    ignite        fire / smoke appears where someone      "מישהו מצית אש"
                  was standing (not fire that was there from the start)
    snatch        someone takes an object that is not     "מישהו חוטף תיק"
                  theirs (it has another owner, or was left alone) and carries it away

    run / approach   a person runs / comes up to another person
    sequence      several of the above, one after the other   "מתקרב לאדם אחר ואז מרים סכין"
                  (by the same person; see "sequences" below)

"Holds" = a wrist keypoint is on (near) the object's box. Detectors flicker
on small objects like knives, so a wrist that touched the object keeps it for
a moment (TOUCH_MEMORY): a knife that disappears in motion blur while it is
swung up still counts. A condition must hold for the rule's `duration`
(short gaps up to GAP are bridged) before an alert fires, and a rule fires
at most once per `cooldown`.

parse() turns text into a rule with our own language model (nlu/, trained
on our phrase dataset) combined with a keyword parser; everything runs
locally, nothing is sent to an outside service. Evaluator.step() takes the
people / objects of one frame and returns the alerts.
"""
import json
import os
import re
import uuid
from typing import Optional

KINDS = ["object", "hold", "raise_object", "hands_up", "person", "ignite", "snatch", "run", "approach"]
# run / approach (2026-11-29): built from what is already there (the skeleton's box over time, the wrist on an
# object), no new model. The object is optional: "מישהו רץ" / "מישהו רץ עם אקדח".
OPTIONAL_OBJECT = {"run", "approach"}
NEEDS_OBJECT = {"object", "hold", "raise_object", "snatch"}
# kinds that are about one person who does it: in a sequence the same person must do all of them
SAME_PERSON = {"hold", "raise_object", "hands_up", "run", "approach", "ignite", "snatch"}

DEFAULT_DURATION = {"run": 0.6, "approach": 0.0, "object": 0.5, "hold": 1.0, "raise_object": 0.4, "hands_up": 1.0, "person": 1.0,
                    "ignite": 0.5, "snatch": 0.3}
DEFAULT_COOLDOWN = 5.0
GAP = 0.7               # s: a condition that is off for less than this is still "on"
TOUCH_MEMORY = 1.5      # s: a wrist that was on an object keeps "holding" it this long
# On a slow computer frames come further apart than GAP: both windows then
# stretch to this many frame intervals, so a raised hand seen on two frames
# 1.2 s apart is one raise, not two separate ones that each last 0 s.
GAP_FRAMES = 2.5
KPT_CONF = 0.3

# COCO keypoints (YOLOv8-pose)
NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 5, 6, 9, 10
WRIST_SHOULDER = {L_WRIST: L_SHOULDER, R_WRIST: R_SHOULDER}

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]
SECURITY = ["gun", "knife", "fire", "smoke"]        # security.pt
# COCO's three bag classes are one class for us (as in indexer.RENAME)
BAG_CLASSES = {"backpack", "handbag", "suitcase"}
RENAME = {c: "bag" for c in BAG_CLASSES}
DEFAULT_CLASSES = sorted({RENAME.get(c, c) for c in COCO + SECURITY})

# words -> detector class, for the keyword parser
OBJECT_WORDS = {
    "knife": ["knife", "knives", "blade", "סכין", "סכינים", "סכינה"],
    "gun": ["gun", "guns", "pistol", "handgun", "rifle", "weapon", "weapons", "firearm",
            "אקדח", "אקדחים", "רובה", "נשק", "נשקים", "כלי נשק"],
    "fire": ["fire", "flames", "flame", "אש", "שריפה", "שרפה", "להבה", "להבות"],
    "smoke": ["smoke", "עשן"],
    "cell phone": ["phone", "cellphone", "mobile", "smartphone", "טלפון", "פלאפון", "נייד", "סמארטפון"],
    "scissors": ["scissors", "מספריים"],
    "bottle": ["bottle", "בקבוק"],
    "cup": ["cup", "mug", "כוס", "ספל"],
    "baseball bat": ["bat", "baseball bat", "מחבט", "אלה"],
    "laptop": ["laptop", "מחשב נייד", "לפטופ"],
    "book": ["book", "ספר"],
    "bag": ["backpack", "bag", "handbag", "purse", "suitcase", "תיק", "תרמיל", "ארנק", "מזוודה", "תיק יד"],
    "umbrella": ["umbrella", "מטריה", "מטרייה"],
    "dog": ["dog", "כלב"],
    "cat": ["cat", "חתול"],
}
# Hebrew names (and a few English synonyms) of the other classes the detector knows. Used only for short
# requests (short_request: "מכונית", "תחפש כיסא", "יש אופניים בחדר"), where the word can only be what to look
# for. In a full sentence it may be just the scenery ("מישהו יושב על כיסא"), so parse_rules does not use them.
SHORT_OBJECT_WORDS = {
    "car": ["מכונית", "מכוניות", "רכב", "רכבים", "אוטו", "vehicle"],
    "bicycle": ["אופניים", "bike"], "motorcycle": ["אופנוע", "אופנועים", "motorbike"],
    "truck": ["משאית", "משאיות"], "bus": ["אוטובוס", "אוטובוסים"], "train": ["רכבת", "רכבות"],
    "airplane": ["מטוס", "מטוסים", "plane"], "boat": ["סירה", "סירות"], "traffic light": ["רמזור", "רמזורים"],
    "fire hydrant": ["ברז כיבוי"], "stop sign": ["תמרור עצור"], "parking meter": ["מדחן"],
    "bench": ["ספסל", "ספסלים"], "bird": ["ציפור", "ציפורים"], "dog": ["כלבה", "כלבים"], "cat": ["חתולה", "חתולים"],
    "horse": ["סוס", "סוסים"], "sheep": ["כבשה", "כבשים"], "cow": ["פרה", "פרות"], "elephant": ["פיל", "פילים"],
    "bear": ["דוב", "דובים"], "zebra": ["זברה", "זברות"], "giraffe": ["גירפה"], "tie": ["עניבה", "עניבות"],
    "frisbee": ["פריזבי"], "skis": ["מגלשיים"], "snowboard": ["סנובורד"], "sports ball": ["כדור", "כדורים", "ball"],
    "kite": ["עפיפון", "עפיפונים"], "baseball glove": ["כפפת בייסבול"], "skateboard": ["סקייטבורד"],
    "surfboard": ["גלשן", "גלשנים"], "tennis racket": ["מחבט טניס"], "wine glass": ["כוס יין"],
    "fork": ["מזלג", "מזלגות"], "spoon": ["כף", "כפית", "כפיות"], "bowl": ["קערה", "קערות"],
    "banana": ["בננה", "בננות"], "apple": ["תפוח", "תפוחים"], "sandwich": ["סנדוויץ", "כריך"],
    "orange": ["תפוז", "תפוזים"], "broccoli": ["ברוקולי"], "carrot": ["גזר"], "hot dog": ["נקניקיה", "נקניקייה"],
    "pizza": ["פיצה"], "donut": ["סופגניה", "סופגנייה", "דונאט"], "cake": ["עוגה", "עוגות"],
    "chair": ["כיסא", "כסא", "כיסאות", "כסאות"], "couch": ["ספה", "ספות", "sofa"], "potted plant": ["עציץ", "עציצים", "plant"],
    "bed": ["מיטה", "מיטות"], "dining table": ["שולחן", "שולחנות", "table"], "toilet": ["אסלה", "שירותים"],
    "tv": ["טלוויזיה", "טלויזיה", "מסך", "television", "monitor"], "laptop": ["מחשב", "מחשבים", "computer"],
    "mouse": ["עכבר"], "remote": ["שלט", "שלט רחוק"], "keyboard": ["מקלדת", "מקלדות"],
    "microwave": ["מיקרוגל"], "oven": ["תנור"], "toaster": ["טוסטר", "מצנם"], "sink": ["כיור"],
    "refrigerator": ["מקרר", "fridge"], "clock": ["שעון", "שעונים"], "vase": ["אגרטל"],
    "teddy bear": ["דובי"], "hair drier": ["מייבש שיער", "פן"], "toothbrush": ["מברשת שיניים"],
    "bag": ["תיקים"], "bottle": ["בקבוקים"], "cup": ["כוסות"], "book": ["ספרים"], "cell phone": ["טלפונים"],
}
RAISE_WORDS = ["raise", "raises", "raising", "raised", "lift", "lifts", "lifting", "swing", "swings",
               "swinging", "wave", "waves", "waving", "brandish", "brandishes", "brandishing",
               "מרים", "מרימה", "מרימים", "הרים", "הרימה", "להרים", "מניף", "מניפה", "הניף", "להניף",
               "מנופף", "מנופפת"]
HOLD_WORDS = ["hold", "holds", "holding", "grab", "grabs", "grabbing", "carry", "carries", "carrying",
              "pick", "picks", "has", "with", "מחזיק", "מחזיקה", "מחזיקים", "אוחז", "אוחזת", "תופס",
              "תופסת", "לוקח", "לוקחת", "עם"]
HAND_WORDS = ["hands", "hand", "arms", "arm", "ידיים", "ידים", "יד", "זרוע", "זרועות"]
BOTH_HANDS = ["hands", "arms", "both", "ידיים", "ידים", "זרועות", "שתי", "שני"]   # plural -> both hands
UP_WORDS = ["up", "למעלה", "מעל"]
PEOPLE_WORDS = ["person", "people", "persons", "someone", "somebody", "anyone", "man", "woman",
                "אדם", "אנשים", "מישהו", "מישהי", "איש", "אישה", "בנאדם"]
PRESENCE_WORDS = ["enter", "enters", "entering", "appears", "appear", "there", "comes", "arrives", "shows",
                  "see", "sees",
                  "נכנס", "נכנסת", "נכנסים", "מופיע", "מופיעה", "מופיעים", "יש", "בחדר", "בפריים", "מגיע", "מגיעה",
                  "רואה", "רואים"]
# who holds: a person word, a hand, or "משהו" (how people often type "מישהו": "משהו רץ עם אקדח")
HOLDER_WORDS = PEOPLE_WORDS + ["hand", "hands", "יד", "ביד", "ידיים", "ידים", "משהו"]
# a weapon in someone's hand is the alert, whatever else they are doing: "runs with a gun" is not
# refused because running cannot be seen, it becomes "holds a gun"
WEAPONS = {"knife", "gun", "baseball bat", "scissors"}
# actions the live system cannot see yet: better "not understood" than a wrong rule
UNSUPPORTED_WORDS = ["fall", "falls", "falling", "fell", "fight", "fights", "fighting", "hit", "hits",
                     "punch", "punches", "kick", "kicks", "scream", "screams",
                     "נופל", "נופלת", "נפל", "נפלה", "רב", "רבים", "מכה",
                     "מרביץ", "מרביצה", "בועט", "צועק", "צועקת", "מתקוטטים"]
# moving fast / closing in on someone: rules of their own (Evaluator._run / _approach)
RUN_WORDS = ["run", "runs", "running", "ran", "flee", "flees", "fleeing", "sprint", "sprints", "sprinting",
             "רץ", "רצה", "רצים", "רצות", "בורח", "בורחת", "בורחים", "דוהר", "דוהרת"]
APPROACH_WORDS = ["approach", "approaches", "approaching", "sneaks up", "sneak up", "comes up to", "goes up to",
                  "מתקרב", "מתקרבת", "מתקרבים", "ניגש", "ניגשת", "מתגנב", "מתגנבת"]
TAKE_WORDS = ["grab", "grabs", "grabbed", "take", "takes", "took", "לוקח", "לוקחת", "לקח", "לקחה", "תופס", "תופסת",
              "חוטף", "חוטפת", "גונב", "גונבת"]
# run / approach are about a PERSON who moves, and approach is about reaching another PERSON. These words say that
# something else moves ("מכונית מתקרבת", "a dog running") or is what they come up to ("מתקרב לדלת").
MOVER_WORDS = ["car", "cars", "vehicle", "vehicles", "truck", "trucks", "bus", "buses", "van", "taxi", "train",
               "motorcycle", "motorcycles", "motorbike", "bike", "bikes", "bicycle", "bicycles", "scooter", "boat",
               "dog", "dogs", "cat", "cats", "bird", "birds", "horse", "horses", "animal", "animals",
               "מכונית", "מכוניות", "רכב", "רכבים", "אוטו", "משאית", "משאיות", "אוטובוס", "אוטובוסים", "טנדר",
               "מונית", "מוניות", "רכבת", "אופנוע", "אופנועים", "אופניים", "קורקינט", "כלב", "כלבה", "כלבים",
               "חתול", "חתולה", "חתולים", "ציפור", "ציפורים", "סוס", "סוסים", "חיה", "חיות"]
PLACE_WORDS = ["door", "gate", "fence", "window", "table", "shelf", "counter", "house", "building", "shop", "store",
               "entrance", "exit", "camera", "wall", "register", "safe",
               "דלת", "שער", "גדר", "חלון", "שולחן", "מדף", "דלפק", "בית", "בניין", "חנות", "כניסה", "יציאה",
               "מצלמה", "קיר", "קופה", "כספת"]
MOVING_PEOPLE = ["men", "women", "guy", "boy", "girl", "child", "children", "kid", "kids", "thief",
                 "גבר", "גברים", "נשים", "ילד", "ילדה", "ילדים", "ילדות", "נער", "נערה", "גנב", "בחור", "בחורה"]
# detector classes nobody runs with in their hand: "רץ עם כלב" is not "a wrist on a dog"
NOT_CARRIED = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "bird", "cat", "dog",
               "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
# taking something that is not yours (needs an object: "steals a bag"; "someone steals" alone is not understood)
SNATCH_WORDS = ["snatch", "snatches", "snatching", "steal", "steals", "stealing", "stole", "rob", "robs",
                "runs off with", "takes away", "grabs and runs", "pickpockets",
                "חוטף", "חוטפת", "חטף", "חטפה", "לחטוף", "גונב", "גונבת", "גנב", "גנבה", "לגנוב", "סוחב",
                "סוחבת", "בורח עם", "בורחת עם", "לוקח בלי רשות"]
# starting a fire ("there is a fire" alone is the object rule)
IGNITE_WORDS = ["ignite", "ignites", "igniting", "set fire", "sets fire", "setting fire", "lights a fire",
                "lighting a fire", "starts a fire", "starting a fire", "arson", "sets on fire", "burns",
                "מצית", "מציתה", "הצית", "הציתה", "להצית", "הצתה", "מדליק אש", "מדליקה אש", "הדליק אש",
                "מבעיר", "מבעירה", "שורף", "שורפת", "שרף", "מעלה באש", "מצית אש"]
HE_NAMES = {"knife": "סכין", "gun": "נשק", "fire": "אש", "smoke": "עשן", "cell phone": "טלפון",
            "scissors": "מספריים", "bottle": "בקבוק", "cup": "כוס", "baseball bat": "מחבט",
            "laptop": "מחשב נייד", "book": "ספר", "bag": "תיק", "umbrella": "מטריה",
            "dog": "כלב", "cat": "חתול"}
HE_NAMES.update({c: w[0] for c, w in SHORT_OBJECT_WORDS.items() if c not in HE_NAMES})
HE_NAMES.update({"mouse": "עכבר מחשב", "remote": "שלט רחוק", "spoon": "כף או כפית"})
EN_NAMES = {"cell phone": "phone", "baseball bat": "bat"}
HEB_NUM = {"אחד": 1, "אחת": 1, "שני": 2, "שתי": 2, "שניים": 2, "שתיים": 2, "שלושה": 3, "שלוש": 3,
           "ארבעה": 4, "ארבע": 4, "חמישה": 5, "חמש": 5, "שישה": 6, "שש": 6, "שבעה": 7, "שבע": 7,
           "שמונה": 8, "תשעה": 9, "תשע": 9, "עשרה": 10, "עשר": 10,
           "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
HE_PREFIX = set("והשבלמכ")


def tokenize(text: str):
    return re.findall(r"[\w֐-׿]+(?:-[\w֐-׿]+)?", text.lower())


def _has(tokens, word):
    """word (maybe several words) in the text; Hebrew prefixes ו/ה/ש/ב/ל/מ/כ allowed."""
    parts = word.split()
    for i in range(len(tokens) - len(parts) + 1):
        ok = True
        for j, p in enumerate(parts):
            t = tokens[i + j].replace("-", "")
            if t == p:
                continue
            extra = len(t) - len(p)
            if 0 < extra <= 2 and t.endswith(p) and set(t[:extra]) <= HE_PREFIX:
                continue
            ok = False
            break
        if ok:
            return True
    return False


def _any(tokens, words):
    return any(_has(tokens, w) for w in words)


def is_hebrew(text: str) -> bool:
    return bool(re.search(r"[֐-׿]", text))


def _number_before(text, unit_regex):
    m = re.search(r"(\d+(?:\.\d+)?)\s*-?\s*(?:" + unit_regex + r")", text)
    if m:
        return float(m.group(1))
    m = re.search(r"(" + "|".join(HEB_NUM) + r")\s+(?:" + unit_regex + r")", text)
    return float(HEB_NUM[m.group(1)]) if m else None


def parse_duration(text: str) -> Optional[float]:
    d = _number_before(text.lower(), r"seconds?|secs?|sec\b|s\b|שניות|שניה|שנייה")
    if d is None and re.search(r"(?<![\w֐-׿])(שנייה|שניה)(?![\w֐-׿])", text):
        d = 1.0
    return d


MORE_THAN = r"(?:\bmore than\b|\bover\b|\babove\b|יותר מ|מעל(?![֐-׿]))"     # not "ומעלה"
AT_LEAST = r"(?:\bat least\b|\bor more\b|\band above\b|\band up\b|לפחות|או יותר|ומעלה|ויותר)"
TIME_UNIT = r"(?:seconds?|secs?|sec\b|s\b|minutes?|שניות|שניה|שנייה|דקות|דקה)"


def parse_people(text: str) -> Optional[int]:
    """the number of people a rule alerts from: "more than 3 people" -> 4,
    "at least 3" / "3 or more" / "3 אנשים ומעלה" -> 3. None = no number."""
    t = text.lower()
    n = _number_before(t, r"people|persons|men|women|children|kids|אנשים|איש|בני אדם|גברים|נשים|ילדים|ילדות")
    if n is None:
        # "יש כבר מעל 4 בחדר": the number right after "more than", the people named elsewhere
        m = re.search(MORE_THAN + r"\s*-?\s*(\d+|" + "|".join(HEB_NUM) + r")(?![\w֐-׿])(?!\s*" + TIME_UNIT + ")", t)
        if m and _any(tokenize(t), PEOPLE_WORDS):
            return int(HEB_NUM.get(m.group(1)) or m.group(1)) + 1
        return None
    if re.search(MORE_THAN, t) and not re.search(AT_LEAST, t):
        return int(n) + 1
    return int(n)


# ------------------------------------------------------------------ short requests
# "אישה", "תחפש איש", "מכונית", "יש כיסא בחדר": only who / what to look for, with nothing said about it. The
# keyword parser wants a word of presence next to a person, and the language model learnt from full sentences
# and answers "none", so these are read here, before both. Every word must be known, otherwise (an action, a
# "לא", a second object) the sentence goes on to them as before.
SHORT_PEOPLE = PEOPLE_WORDS + ["בן אדם", "בני אדם", "גבר", "גברים", "נשים", "ילד", "ילדה", "ילדים", "ילדות",
                               "תינוק", "תינוקת", "נער", "נערה", "בחור", "בחורה",
                               "men", "women", "guy", "boy", "girl", "child", "children", "kid", "kids", "baby", "human"]
SHORT_FILLER = set("""תחפש תחפשי חפש חפשי לחפש תמצא תמצאי מצא מצאי תזהה תזהי זהה זהי לזהות תראה תראי תתריע תתריעי
    התרע התריעי תודיע תודיעי לי את על אם כש כאשר יש כשיש שיש כשרואים רואה רואים אתה מופיע מופיעה מופיעים נכנס נכנסת נכנסים מגיע מגיעה
    בחדר לחדר בפריים לפריים בתמונה במצלמה פה כאן בבקשה
    find search look detect show alert notify warn tell me us for when if there is are a an any the see you appears
    enters in room frame view please""".split())
# the pose model sees a person, not who they are: said when the request names it
WHO_WORDS = ["איש", "אישה", "man", "woman"] + [w for w in SHORT_PEOPLE if w not in PEOPLE_WORDS
                                               and w not in ("בן אדם", "בני אדם", "human")]


def _short_words():
    """[(words of the phrase, class)], longest phrase first; "person" for people."""
    out = [(w, c) for d in (OBJECT_WORDS, SHORT_OBJECT_WORDS) for c, ws in d.items() for w in ws]
    out += [(c, RENAME.get(c, c)) for c in COCO + SECURITY if c != "person"]
    out += [(w, "person") for w in SHORT_PEOPLE]
    return sorted({(tuple(w.split()), c) for w, c in out}, key=lambda x: (-len(x[0]), x))


_SHORT = _short_words()


def _read_short(tokens):
    """-> (the classes named, the words that are neither a class nor filler)"""
    found, unknown, i = [], [], 0
    while i < len(tokens):
        hit = None
        for exact in (True, False):          # "שלט" is a remote before it is ש + "לט"
            for parts, cls in _SHORT:
                here = tokens[i:i + len(parts)]
                if len(here) < len(parts):
                    continue
                if tuple(here) == parts or (not exact and (
                        _has(here, " ".join(parts)) or (len(parts) == 1 and here[0] == parts[0] + "s"))):
                    hit = (len(parts), cls)
                    break
            if hit or tokens[i] in SHORT_FILLER:
                break
        if hit:
            if hit[1] not in found:
                found.append(hit[1])
            i += hit[0]
            continue
        if tokens[i] not in SHORT_FILLER:
            unknown.append(tokens[i])
        i += 1
    return found, unknown


def short_request(text, classes=None):
    """{"kind", "object", "hands"} when the text only names one thing to look for, else None."""
    found, unknown = _read_short(tokenize(text))
    if found == ["person"] and parse_people(text):           # "שני גברים": the number is read by parse_people
        unknown = [w for w in unknown if not w.isdigit() and w not in HEB_NUM]
    if unknown or len(found) != 1:
        return None
    if found[0] == "person":
        return {"kind": "person", "object": "", "hands": 0}
    if found[0] not in set(classes or DEFAULT_CLASSES):
        return None
    return {"kind": "object", "object": found[0], "hands": 0}


def make_rule(text, kind, obj="", min_people=1, duration=None, cooldown=None,
              description="", source="rules", label="", hands=2):
    kind = kind if kind in KINDS else None
    if kind is None:
        return None
    if kind == "snatch" and not obj:
        obj = "bag"
    rule = {
        "id": uuid.uuid4().hex[:8], "text": text, "kind": kind,
        "object": obj if kind in NEEDS_OBJECT or kind in OPTIONAL_OBJECT or (kind == "ignite" and obj in FIRE_CHOICES) else "",
        "min_people": max(1, int(min_people or 1)) if kind == "person" else 1,
        "hands": (1 if int(hands or 2) == 1 else 2) if kind == "hands_up" else 0,
        "duration": float(duration) if duration is not None else DEFAULT_DURATION[kind],
        "cooldown": float(cooldown) if cooldown is not None else DEFAULT_COOLDOWN,
        "source": source,
    }
    he = is_hebrew(text)
    rule["description"] = description or describe(rule, he)
    rule["label"] = label or short_label(rule, he)
    rule["lang"] = "he" if he else "en"
    return rule


def _what(rule, hebrew):
    """the event in a few words: 'someone raises a knife' / 'מישהו מרים סכין'."""
    if rule["kind"] == "sequence":
        return _sequence_what(rule, hebrew)
    o, k, n = rule["object"], rule["kind"], rule["min_people"]
    o = HE_NAMES.get(o, o) if hebrew else EN_NAMES.get(o, o)
    if hebrew:
        return {
            "object": f"רואים {o}",
            "hold": f"מישהו מחזיק {o}",
            "raise_object": f"מישהו מרים {o}",
            "hands_up": "מישהו מרים יד" if rule.get("hands") == 1 else "מישהו מרים את שתי הידיים",
            "person": "מישהו בפריים" if n == 1 else f"{n} אנשים או יותר בפריים",
            "ignite": "מישהו מצית אש",
            "snatch": f"מישהו לוקח {o} שלא שלו",
            "run": f"מישהו רץ עם {o}" if o else "מישהו רץ",
            "approach": f"מישהו מתקרב לאדם אחר עם {o}" if o else "מישהו מתקרב לאדם אחר",
        }[k]
    return {
        "object": f"a {o} is in view",
        "hold": f"someone holds a {o}",
        "raise_object": f"someone raises a {o}",
        "hands_up": "someone raises a hand" if rule.get("hands") == 1 else "someone raises both hands",
        "person": "someone is in view" if n == 1 else f"{n} or more people in view",
        "ignite": "someone starts a fire",
        "snatch": f"someone takes a {o} that is not theirs",
        "run": f"someone runs with a {o}" if o else "someone runs",
        "approach": f"someone comes up to another person with a {o}" if o else "someone comes up to another person",
    }[k]


def short_label(rule, hebrew=False):
    w = _what(rule, hebrew)
    return w[0].upper() + w[1:] if not hebrew else w


def describe(rule, hebrew=False):
    """the confirmation the user reads: 'I'll alert you when ...'."""
    w = _what(rule, hebrew)
    return (f"אתריע לך כש-{w}" if w[0].isdigit() else f"אתריע לך כש{w}") if hebrew else f"I'll alert you when {w}"


def _verb_at(tokens, words):
    """(first, after last) token of the first of `words` in the text ("שרץ", "comes up to"), or None."""
    bare = [t[1:] if t[:1] in "שוה" and len(t) > 2 else t for t in tokens]
    for i in range(len(tokens)):
        for w in words:
            parts = w.split()
            if parts in (tokens[i:i + len(parts)], bare[i:i + len(parts)]) or _has(tokens[i:i + 1], w):
                return i, i + len(parts)
    return None


def _person_moves(tokens, verb):
    """False when what moves is a vehicle or an animal: "מכונית מתקרבת", "מתקרבת מכונית", "a dog running"."""
    before = tokens[:verb[0]]
    if _any(before, HOLDER_WORDS + MOVING_PEOPLE):
        return True
    after = [t[1:] if t[:1] == "ה" else t for t in tokens[verb[1]:verb[1] + 1]]
    return not (_any(before, MOVER_WORDS) or any(t in MOVER_WORDS for t in after))


def _to_a_thing(tokens, verb):
    """True when what they come up to is named and is not a person: "מתקרב לדלת", "approaches the red car"."""
    rest = tokens[verb[1]:]
    things = MOVER_WORDS + PLACE_WORDS + [w for ws in OBJECT_WORDS.values() for w in ws]
    if rest[:1] == ["אל"]:
        rest = rest[1:2]
    elif rest and is_hebrew(rest[0]):
        rest = rest[:1] if rest[0].startswith("ל") else []
    else:
        rest = rest[:3]                                  # "the red car"
        for i, t in enumerate(rest):
            if t in ("with", "holding", "carrying", "from", "and", "in", "on", "near") or _any([t], HOLDER_WORDS + MOVING_PEOPLE):
                rest = rest[:i]
                break
    return _any(rest, things)


def motion(tokens):
    """"run" / "approach" when the sentence is about a person who does it, else None."""
    verb = _verb_at(tokens, APPROACH_WORDS)
    if verb and _person_moves(tokens, verb) and not _to_a_thing(tokens, verb):
        return "approach"
    verb = _verb_at(tokens, RUN_WORDS)
    return "run" if verb and _person_moves(tokens, verb) else None


def parse_rules(text: str, classes=None) -> Optional[dict]:
    """Keyword parser (Hebrew + English). None = not understood."""
    classes = set(classes or DEFAULT_CLASSES)
    tokens = tokenize(text)
    obj = ""
    # longest words first: "מחשב נייד" is a laptop, not a phone ("נייד")
    for cls, w in sorted(((c, w) for c, ws in OBJECT_WORDS.items() for w in ws), key=lambda x: -len(x[1].split())):
        if cls in classes and _has(tokens, w):
            obj = cls
            break
    if not obj:   # any other detector class named in English ("a red cup" -> cup)
        for cls in sorted(classes, key=len, reverse=True):
            if cls != "person" and _has(tokens, cls):
                obj = cls
                break
    duration = parse_duration(text)
    raising = _any(tokens, RAISE_WORDS)
    hands = _any(tokens, HAND_WORDS)
    up = _any(tokens, UP_WORDS)
    holding = _any(tokens, HOLD_WORDS)
    n_people = parse_people(text)
    low = " " + " ".join(tokens) + " "

    if _any(tokens, IGNITE_WORDS) or any(f" {w} " in low for w in IGNITE_WORDS if " " in w):
        return make_rule(text, "ignite", "", duration=duration, source="rules")
    if (obj and obj not in ("fire", "smoke")) and (_any(tokens, SNATCH_WORDS) or any(f" {w} " in low for w in SNATCH_WORDS if " " in w)):
        return make_rule(text, "snatch", obj, duration=duration, source="rules")
    move = motion(tokens)
    if move and _verb_at(tokens, RUN_WORDS) and obj and obj not in ("fire", "smoke") and _any(tokens, TAKE_WORDS):
        return make_rule(text, "snatch", obj, duration=duration, source="rules")     # "grabs a purse and runs"
    if move and not raising and obj not in ("fire", "smoke"):
        return make_rule(text, move, "" if obj in NOT_CARRIED else obj, duration=duration, source="rules")
    held = bool(obj) and holding and _any(tokens, HOLDER_WORDS)
    if _any(tokens, UNSUPPORTED_WORDS + SNATCH_WORDS) and not (obj in WEAPONS and (held or raising)):
        return None
    if hands and (raising or up) and not obj:
        kind = "hands_up"
    elif obj and raising:
        kind = "raise_object"
    elif held:
        kind = "hold"
    elif obj:
        kind = "object"
    elif n_people or (_any(tokens, PEOPLE_WORDS) and _any(tokens, PRESENCE_WORDS)):
        kind = "person"
    else:
        return None
    n_hands = 2 if _any(tokens, BOTH_HANDS) or "hands up" in text.lower() else 1
    return make_rule(text, kind, obj, n_people or 1, duration, source="rules", hands=n_hands)


# ------------------------------------------------------------------ our language model
# How the model (nlu/model.npz) and the keyword parser are combined. Measured
# on nlu/data (python nlu/evaluate.py): the model is better at the kind of
# request in free sentences and at "one hand / both hands"; the keywords are
# better at naming the object. So:
#   * both agree on the kind        -> that kind; object from the keywords when they found one
#   * keywords found nothing        -> the model, only if it is sure (MODEL_SURE)
#   * they disagree                 -> the model if it is very sure (MODEL_OVERRIDE), else the keywords
# The two thresholds were set by hand before looking at the test sets.
# The object head always names one of the classes it was trained on, also for an object no detector
# knows ("מישהו מחזיק פטיש" came out as "holds a bag"): when the keywords found no object, the model's
# object is used only if it is sure of it (MODEL_SURE again), otherwise the sentence is not understood.
MODEL_SURE = 0.6
MODEL_OVERRIDE = 0.8
# A sentence encoder that knows meaning (nlu "e5", 2026-11-29) is right more often than the keywords, and its
# probabilities are spread over more kinds, so it decides from 0.4. Chosen on one half of the test sentences
# and reported on the other half (nlu/results/eval_2026-11-29_encoders.txt).
SENTENCE_SURE = SENTENCE_OVERRIDE = 0.4
SENTENCE_OBJECT = 0.6            # how sure it must be of an object the keywords did not find
SNATCH_NEEDS_OBJECT = True       # a snatch only the model saw is a rule only with an object it is sure of


def thresholds(encoder):
    """(sure, override, sure of the object) for a model with this encoder."""
    if encoder in (None, "hash"):
        return MODEL_SURE, MODEL_OVERRIDE, MODEL_SURE
    return SENTENCE_SURE, SENTENCE_OVERRIDE, SENTENCE_OBJECT


def rule_objects(rule):
    """the detector classes a rule needs (what the live server must detect)."""
    if rule["kind"] == "sequence":
        return set().union(*(rule_objects(s) for s in rule["steps"]))
    if rule["kind"] == "ignite":
        return set(FIRE_CHOICES.get(rule.get("object") or "fire_or_smoke"))
    if rule.get("object") in FIRE_CHOICES:
        return set(FIRE_CHOICES[rule["object"]])
    return {rule["object"]} if rule.get("object") else set()


def _nlu():
    try:
        from nlu.model import load
    except ImportError:
        return None
    return load()


def nlu_info():
    m = _nlu()
    return {"model": bool(m), "encoder": m.encoder_name if m else None,
            "trained_on": m.trained_on if m else None}


def understand(text, classes=None):
    """-> {"kind", "object", "hands", "source", "confidence"}; kind "none" = not understood
    ("missing": "object" = an object rule, but which object is not known)."""
    u = _understand(text, classes)
    if u["kind"] in NEEDS_OBJECT and u["kind"] != "snatch" and not u["object"]:      # snatch: a bag by default
        return {"kind": "none", "object": "", "hands": 0, "source": u["source"], "confidence": u["confidence"],
                "missing": "object", "why": u.get("why")}
    return u


def _understand(text, classes=None):
    """-> {"kind", "object", "hands", "source", "confidence", "why"}. "why" records what each part saw and
    which one decided, so a rule can be traced back: the keyword parser's reading, the language model's
    probabilities, the thresholds used, and a short reason code."""
    short = short_request(text, classes)
    if short:
        return {**short, "source": "rules", "confidence": None,
                "why": {"keywords": short, "model": None, "thresholds": None,
                        "decided": "keywords: a short request, only what to look for"}}
    kw = parse_rules(text, classes)
    k = {"kind": kw["kind"], "object": kw["object"], "hands": kw.get("hands", 0)} if kw else None
    why = {"keywords": k, "model": None, "thresholds": None, "decided": ""}

    def done(d, decided):
        why["decided"] = decided
        return {**d, "why": why}

    if k and k["kind"] in OPTIONAL_OBJECT:      # kinds the language model was never trained on: the keywords decide
        return done({**k, "source": "rules", "confidence": None}, "keywords: a kind only the keywords know")
    tokens = tokenize(text)
    unread = k is None or (k["kind"] == "person" and not parse_people(text))
    if unread and _verb_at(tokens, RUN_WORDS + APPROACH_WORDS) and not motion(tokens):
        # "someone comes up to the door": the language model never saw such requests and guesses ("starts a fire")
        return done({"kind": "none", "object": "", "hands": 0, "source": "rules", "confidence": None},
                    "keywords: running or coming up, but not by a person or not to a person")
    m = _nlu()
    if m is None:
        return done({**(k or {"kind": "none", "object": "", "hands": 0}), "source": "rules", "confidence": None},
                    "keywords: no language model loaded")
    p = m.predict(text)
    encoder = getattr(m, "encoder_name", None)
    sure, override, sure_obj = thresholds(encoder)
    why["model"] = {"encoder": encoder or "hash", "kind": p["kind"], "kind_p": round(float(p["kind_p"]), 3),
                    "object": p.get("object", ""), "object_p": round(float(p.get("object_p", 0)), 3),
                    "hands": int(p.get("hands") or 0)}
    why["thresholds"] = {"sure": sure, "override": override, "object": sure_obj}
    mk = {"kind": p["kind"], "object": p["object"] if p["kind"] in NEEDS_OBJECT and p["object_p"] >= sure_obj else "",
          "hands": p["hands"] if p["kind"] == "hands_up" else 0}
    conf = round(p["kind_p"], 2)
    if k is None:
        if mk["kind"] == "snatch" and not mk["object"] and SNATCH_NEEDS_OBJECT and encoder not in (None, "hash"):
            # "חטיפה של ילד", "גונב מהמדף": without this, a snatch with no object becomes "snatches a bag"
            return done({"kind": "none", "object": "", "hands": 0, "source": "model", "confidence": conf,
                         "missing": "object"}, "model: a snatch with no object it is sure of")
        if p["kind_p"] >= sure:
            return done({**mk, "source": "model", "confidence": conf}, "model: no keyword reading, model sure enough")
        return done({"kind": "none", "object": "", "hands": 0, "source": "model", "confidence": conf},
                    "nobody: no keyword reading, model not sure enough")
    if mk["kind"] == "none" and k["kind"] != "none" and partial_words(text):
        # "שני אנשים הולכים מכות": the keywords have a rule for part of it and the rest is something no rule
        # sees. The model's "nothing here" does not cancel it: parse() names what is left out and asks first.
        return done({**k, "source": "rules", "confidence": conf}, "keywords: partial request, model's 'none' ignored")
    if k["kind"] == mk["kind"] or p["kind_p"] >= override:
        kind = mk["kind"]
        obj = (k["object"] or mk["object"]) if kind in NEEDS_OBJECT else ""
        hands = mk["hands"] if kind == "hands_up" else 0
        agree = k["kind"] == mk["kind"]
        return done({"kind": kind, "object": obj, "hands": hands,
                     "source": "model+rules" if agree else "model", "confidence": conf},
                    "both agree" if agree else "model: overrules the keywords (above the override threshold)")
    return done({**k, "source": "rules", "confidence": conf}, "keywords: model disagrees but is below override")


# Parts of a request that no rule can see (2026-11-29, from the Sheet of sentences people wrote: "משהו רץ עם
# אקדח", "מתקרב עם סכין לגב של...", "שני אנשים הולכים מכות"). When the rest makes a rule, the user is told
# which words are left out and asked before the partial rule runs, instead of it running silently.
PARTIAL_WORDS = {
    # moving
    "נופל", "נופלת", "נפל", "נפלה", "קופץ", "קופצת",
    "מסתתר", "מסתתרת", "מטפס", "מטפסת", "שוכב", "שוכבת",
    # violence / sounds / looks
    "מכות", "מרביץ", "מרביצה", "מתקוטט", "מתקוטטים", "דוחף", "דוחפת", "בועט", "בועטת", "שובר", "שוברת",
    "פורץ", "פורצת", "צועק", "צועקת", "צורח", "צורחת", "בוכה", "חשוד", "חשודה", "חשודים", "חשודות",
    "מוזר", "מוזרה", "עצבני", "עצבנית", "לחוץ", "לחוצה",
    # where from: "מתקרב לגב של..." is an approach, but from behind is not checked (no body direction)
    "לגב", "בגב", "מאחור", "מאחורי", "מאחוריו", "מאחוריה", "behind",
    "fall", "falls", "falling", "fell", "jump",
    "jumps", "jumping", "hide", "hides",
    "hiding", "climb", "climbs", "climbing", "fight", "fights", "fighting", "punch", "punches", "kick", "kicks",
    "push", "pushes", "shout", "shouts", "shouting", "scream", "screams", "screaming", "cry", "cries", "crying",
    "suspicious", "weird", "strange", "nervous",
}
_HE_PREFIX = ("כש", "ש", "ו", "ה", "כ", "ל", "ב", "מ")


def partial_words(text, rule=None):
    """the words of `text` that name something no rule detects (PARTIAL_WORDS), as written. Words the rule
    itself stands on are left out ("בורח עם" of a snatch rule)."""
    low = " " + " ".join(tokenize(text)) + " "
    if rule and rule.get("kind") == "snatch":
        for w in SNATCH_WORDS:
            low = low.replace(f" {w} ", " ")
    kind = rule.get("kind") if rule else None
    names = PARTIAL_WORDS
    if kind not in OPTIONAL_OBJECT:        # the rule is about something else: moving is left out of it, so say so
        names = names | {w for w in RUN_WORDS + APPROACH_WORDS if " " not in w}
    elif not rule["object"]:               # "רץ עם כלב": the rule sees the running, not the dog
        names = names | set(MOVER_WORDS)
    escape = set(RUN_WORDS)
    out = []
    for tok in low.split():
        base = tok if tok in names else next(
            (tok[len(p):] for p in _HE_PREFIX if tok.startswith(p) and tok[len(p):] in names), None)
        if kind == "snatch" and base in escape:
            continue                       # running off with it is part of a snatch
        if base and base not in out:
            out.append(base)               # "שרץ" is shown as "רץ"
    return out


def partial_note(words, rule, he=True):
    w = ", ".join(f'"{x}"' for x in words)
    label = rule["label"]
    if he:
        when = ("כשיש " if label[:1].isdigit() else "כש") + label
        return f"את {w} אני עוד לא יודעת לזהות, אז אתריע רק {when}. להפעיל ככה?"
    return f"I can't detect {w} yet, so I'd only alert when {label[:1].lower() + label[1:]}. Turn it on like that?"


# what people ask for that no rule sees, besides PARTIAL_WORDS. Only used to say why a request was refused.
NOT_SEEN = {"יושב", "יושבת", "יושבים", "עומד", "עומדת", "עומדים", "הולך", "הולכת", "הולכים", "ישן", "ישנה",
            "מעשן", "מעשנת", "זז", "זזה", "אוכל", "אוכלת", "שותה", "מדבר", "מדברת", "תנועה",
            "sits", "sitting", "stands", "standing", "walks", "walking", "sleeps", "sleeping", "smokes", "smoking",
            "moves", "moving", "eats", "eating", "drinks", "drinking", "talks", "talking", "movement"}


def refusal(text, he=True):
    """why a request was not understood, naming the words that stopped it."""
    tokens = tokenize(text)
    seen = partial_words(text)
    moving = [w for w in seen if w in RUN_WORDS + APPROACH_WORDS]
    seen = [w for w in seen if w not in moving] + [t for t in tokens if t in NOT_SEEN]
    q = lambda ws: ", ".join(f'"{w}"' for w in ws)
    if seen:
        return f"את {q(seen)} אני עוד לא יודעת לזהות." if he else f"I can't detect {q(seen)} yet."
    if moving:
        return (f"את {q(moving)} אני יודעת לזהות רק כשאדם רץ או מתקרב לאדם אחר." if he else
                f"I can only detect {q(moving)} when a person runs or comes up to another person.")
    unknown = _read_short(tokens)[1]
    if 0 < len(unknown) <= 2:                # more than that: the whole sentence is new, not a word in it
        return (f"לא הבנתי את {q(unknown)}, או שאני עוד לא יודעת לזהות את זה 🤔" if he else
                f"I didn't understand {q(unknown)}, or I can't detect that yet 🤔")
    return "את זה אני עוד לא יודעת לזהות, או שלא הבנתי 🤔" if he else "I can't detect that yet, or I didn't understand 🤔"


# ------------------------------------------------------------------ sequences: "X and then Y"
# "מישהו מתקרב לאדם אחר ואז מרים סכין": the sentence is cut at the words of order and every part is read on its
# own, exactly like a sentence with one condition (keywords + language model), so a step can be any kind of rule.
# A sentence without a word of order never gets here. A plain "ו" is not one: "רץ ומרים סכין" says nothing about
# which comes first.
SEQUENCE_WINDOW = 10.0           # s from the end of one step to the start of the next, unless the sentence says
THEN = re.compile(r"[\s,.;]*(?<!\w)(?:ואז|ו?אחר[ -]כך|ו?אחרי זה|ו?אחרי כן|ו?לאחר מכן|"
                  r"(?:and )?then|(?:and )?after that|(?:and )?afterwards|followed by)(?!\w)[\s,]*", re.I)
WITHIN = re.compile(r"[\s,]*(?<!\w)(?:בתוך|תוך|within)\s+(?:(\d+(?:\.\d+)?|" + "|".join(HEB_NUM) + r")\s+)?"
                    r"(שניות|שנייה|שניה|דקות|דקה|seconds?|secs?|minutes?)(?!\w)", re.I)
# "if someone raises a knife then alert me": what to do, not another step
ALERT_WORDS = {"תתריע", "תתריעי", "התרע", "התריעי", "תודיע", "תודיעי", "תגיד", "תגידי", "תשלח", "תשלחי", "שלח", "שלחי",
               "תצפצף", "תצפצפי", "התראה", "התרעה", "alert", "notify", "tell", "warn", "send", "beep"}
PRONOUNS = {"הוא", "היא", "הם", "הן", "מיד", "גם", "he", "she", "they", "immediately", "also"}
IT_WORDS = {"אותו", "אותה", "it"}


def split_steps(text):
    """-> (the parts of an ordered sentence, seconds allowed between them or None). One part = not a sequence."""
    if not THEN.search(text):
        return [text], None
    window = None
    m = WITHIN.search(text)
    if m:
        n = float(HEB_NUM.get((m.group(1) or "1").lower()) or m.group(1) or 1)
        window = n * (60 if m.group(2).lower().startswith(("דק", "min")) else 1)
        text = text[:m.start()] + " " + text[m.end():]
    parts = [p.strip(" ,.;") for p in THEN.split(text)]
    parts = [p for p in parts if tokenize(p) and not set(tokenize(p)) & ALERT_WORDS or p is parts[0]]
    return [p for p in parts if tokenize(p)], window


def _step_text(part, last_object, he):
    """a later part made a sentence of its own: "מרים אותה" (after a knife) -> "מישהו מרים סכין"."""
    words = part.split()
    while len(words) > 1 and words[0].lower() in PRONOUNS:
        words = words[1:]
    if last_object and not (set(_read_short(tokenize(part))[0]) - {"person"}):
        name = HE_NAMES.get(last_object, last_object) if he else "the " + EN_NAMES.get(last_object, last_object)
        words = [name if w.lower().strip(",.") in IT_WORDS and not _any(tokenize(" ".join(words[i + 1:i + 2])), PEOPLE_WORDS)
                 else w for i, w in enumerate(words)]
    part = " ".join(words)
    tokens = tokenize(part)
    if not _any(tokens, HOLDER_WORDS + MOVING_PEOPLE + PRESENCE_WORDS + MOVER_WORDS) and _read_short(tokens)[1]:
        part = ("מישהו " if he else "someone ") + part         # "מחזיק סכין" needs someone who holds
    return part


def _parse_sequence(text, classes, he):
    """the answer of parse() for an ordered sentence, or None when it is not one (or no part of it is a rule)."""
    parts, window = split_steps(text)
    if len(parts) < 2:
        return None
    steps, left_out, missing, notes, whys, last_object = [], [], [], [], [], ""
    for part in parts:
        t = _step_text(part, last_object, he)
        u = understand(t, classes)
        one = _parse(t, classes, he, u)
        whys.append({"text": part, **(u.get("why") or {})})
        rule = one["rule"]
        if not rule:
            missing.append(part)
            continue
        left_out += [w for w in one.get("partial", []) if w not in left_out]
        extra = rule["description"][len(describe(rule, he)):]        # "I cannot tell a woman from a man"
        if extra and extra not in notes:
            notes.append(extra)
        last_object = rule["object"] or last_object
        steps.append(rule)
    if not steps:
        return None
    why = {"keywords": None, "model": None, "thresholds": None, "steps": whys,
           "decided": "sequence: each step was read on its own"}
    rule = make_sequence(text, steps, window) if len(steps) > 1 else {**steps[0], "text": text}
    rule["description"] += "".join(notes) if len(steps) > 1 else ""
    rule["why"] = why
    out = {"rule": rule, "source": rule["source"], "why": why}
    if missing or left_out:                  # a step no rule sees: say which, and ask before running the rest
        out["partial"] = missing + left_out
        out["note"] = partial_note(out["partial"], rule, he)
    return out


def make_sequence(text, steps, window=None, cooldown=None, source=None):
    """a rule that fires when `steps` (rules of the other kinds) happen one after the other."""
    he = is_hebrew(text)
    rule = {"id": uuid.uuid4().hex[:8], "text": text, "kind": "sequence", "object": "", "min_people": 1, "hands": 0,
            "steps": steps, "window": min(600.0, max(1.0, float(window or SEQUENCE_WINDOW))),
            "duration": sum(s["duration"] for s in steps),
            "cooldown": float(cooldown) if cooldown is not None else DEFAULT_COOLDOWN,
            "source": source or "+".join(sorted({x for s in steps for x in s["source"].split("+")})), "confidence": None,
            "lang": "he" if he else "en"}
    rule["description"] = describe(rule, he) + _sequence_terms(rule, he)
    rule["label"] = short_label(rule, he)
    return rule


def _sequence_terms(rule, he):
    same = sum(s["kind"] in SAME_PERSON or (i == 0 and s["kind"] == "person" and s["min_people"] == 1)
               for i, s in enumerate(rule["steps"])) > 1
    w = f"{rule['window']:g}"
    if he:
        return f" ({'אותו אדם, ' if same else ''}עד {w} שניות בין שלב לשלב)"
    return f" ({'the same person, ' if same else ''}up to {w} seconds between steps)"


def _sequence_what(rule, hebrew):
    out = []
    for i, s in enumerate(rule["steps"]):
        w = _what(s, hebrew)
        if i and s["kind"] == "person" and s["min_people"] == 1:
            w = "עוד אדם נכנס לפריים" if hebrew else "another person comes into view"
        elif i:
            w = w.removeprefix("מישהו " if hebrew else "someone ")
        out.append(w)
    return (" ואז " if hebrew else " and then ").join(out)


def rule_key(rule):
    """two rules with the same key are the same alert."""
    return (rule["kind"], rule["object"], rule["min_people"], rule.get("hands", 0),
            tuple(rule_key(s) for s in rule.get("steps", ())), rule.get("window"))


def parse(text: str, classes=None) -> dict:
    """-> {"rule": rule, "source"} or {"rule": None, "reason", "source"}"""
    classes = list(classes or DEFAULT_CLASSES)
    he = is_hebrew(text)
    out = _parse_sequence(text, classes, he)
    if out:
        return out
    u = understand(text, classes)
    out = _parse(text, classes, he, u)
    out["why"] = u.get("why")
    if out.get("rule"):
        out["rule"]["why"] = u.get("why")
    return out


def _parse(text, classes, he, u):
    if u.get("missing") == "object":
        named = [c for c in _read_short(tokenize(text))[0] if c != "person" and c in classes]
        if named:                            # "מישהו מחזיק מזלג": the detector knows it, this sentence does not use it
            o = HE_NAMES.get(named[0], named[0]) if he else EN_NAMES.get(named[0], named[0])
            return {"rule": None, "source": u["source"], "reason":
                    f"{o} אני יודעת לזהות, אבל לא במשפט כזה. אפשר לבקש רק \"{o}\", ואתריע כשרואים {o}." if he else
                    f"I can detect a {o}, but not in a sentence like this. Ask just for \"{o}\" and I'll alert when it is in view."}
        return {"rule": None, "source": u["source"], "reason":
                "הבנתי שמדובר בחפץ, אבל זה לא חפץ שהגלאי מכיר" if he else
                "I understood this is about an object, but not one the detector knows"}
    if u["kind"] == "none":
        return {"rule": None, "source": u["source"], "reason": refusal(text, he)}
    if u["kind"] in NEEDS_OBJECT and u["object"] not in set(classes):
        return {"rule": None, "source": u["source"], "reason":
                f"הגלאי לא מכיר \"{u['object']}\"" if he else f"the detector does not know \"{u['object']}\""}
    rule = make_rule(text, u["kind"], u["object"], parse_people(text) or 1, parse_duration(text),
                     source=u["source"], hands=u["hands"] or 2)
    rule["confidence"] = u["confidence"]
    if rule["kind"] == "person" and _any(tokenize(text), WHO_WORDS):
        rule["description"] += (". אני רואה שיש אדם, אבל לא אם זה גבר, אישה או ילד, אז אתריע על כל אדם" if he else
                                ". I can see a person, but not whether it is a man, a woman or a child, so I'll alert on anyone")
    out = {"rule": rule, "source": u["source"]}
    left_out = partial_words(text, rule)
    if left_out:
        out["partial"] = left_out
        out["note"] = partial_note(left_out, rule, he)
    return out


# ------------------------------------------------------------------ evaluation
# Building blocks, each a small function of what one or more frames show:
#   on(wrist, object)        a wrist on / next to an object's box
#   held(person, object)     on(...) recently (TOUCH_MEMORY): survives a few frames the detector misses
#   raised(person, wrist)    the wrist above its shoulder
#   near(person, box)        the person's box close to a box
#   appeared(object)         an object track that was not there when the stream started
#   owner(object)            the person who stayed next to an object longest (OWN_TIME at least)
#   moved(object, since)     how far the object travelled since a moment
# The kinds of rules combine them (Evaluator.conditions).
FIRE = {"fire", "smoke"}
# "fire_or_smoke" is a pseudo-class: an object rule / an ignite rule that accepts both
FIRE_CHOICES = {"fire": {"fire"}, "smoke": {"smoke"}, "fire_or_smoke": FIRE}
PRESENCE_BEFORE = 10.0   # s: someone near the spot this long before a fire is first seen -> they lit it
STREAM_SETTLE = 3.0      # s: fire already there in the first seconds of a stream is not an ignition
OWN_TIME = 1.5           # s next to an object to own it (or for an object to be "left" somewhere)
SNATCH_MOVE = 0.5        # the object travelled this x the taker's height since they touched it
# run: the person's box centre moves RUN_SPEED of their own height per second, measured over RUN_WINDOW s
# (walking past a camera is ~0.5-1 height/s, running 2+). approach: the distance to another person, in
# heights, dropped by APPROACH_DROP within APPROACH_WINDOW s, they are now within APPROACH_NEAR, and it is
# THIS person who did the moving (more of the closing than the other). Set by hand, not tuned on any test set.
RUN_SPEED = 1.5
RUN_WINDOW = 1.0
APPROACH_WINDOW = 2.0
APPROACH_DROP = 0.6
APPROACH_NEAR = 1.2


def _kp(p, i):
    k = p["kpts"][i]
    return (k[0], k[1]) if k[2] >= KPT_CONF else None


def _near(pt, box, pad):
    x, y = pt
    x1, y1, x2, y2 = box
    return x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad


def _raised(p, wrist):
    """wrist above its shoulder (image y grows downwards)."""
    w = _kp(p, wrist)
    s = _kp(p, WRIST_SHOULDER[wrist]) or _kp(p, L_SHOULDER if wrist == R_WRIST else R_SHOULDER)
    return bool(w and s and w[1] < s[1])


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _box_gap(a, b):
    """0 when two boxes overlap, else the distance between their edges."""
    dx = max(b[0] - a[2], a[0] - b[2], 0)
    dy = max(b[1] - a[3], a[1] - b[3], 0)
    return (dx * dx + dy * dy) ** 0.5


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _pid(p, i):
    return p.get("id", -1) if p.get("id", -1) != -1 else f"i{i}"


def _height(p):
    return max(1.0, p["box"][3] - p["box"][1])


class ObjectTracker:
    """Gives every object an id across frames (greedy, per class: best IoU, or
    the closest centre within 1.5 object sizes). The detectors run frame by
    frame without tracking; snatching and ignition need to know that it is
    the same bag / the same fire."""

    def __init__(self):
        self.tracks = {}       # id -> {cls, box, first, last, first_box}
        self.next = 1

    def update(self, objects, now, max_age):
        free = {tid for tid, t in self.tracks.items() if now - t["last"] <= max_age}
        for o in sorted(objects, key=lambda o: -o["conf"]):
            best, score = None, 0.0
            for tid in free:
                t = self.tracks[tid]
                if t["cls"] != o["cls"]:
                    continue
                size = max(t["box"][2] - t["box"][0], t["box"][3] - t["box"][1], 1.0)
                sc = max(_iou(t["box"], o["box"]), 0.5 * (1 - _dist(_center(t["box"]), _center(o["box"])) / (1.5 * size)))
                if sc > score:
                    best, score = tid, sc
            if best is None or score <= 0.05:
                best = self.next
                self.next += 1
                self.tracks[best] = {"cls": o["cls"], "first": now, "first_box": o["box"]}
            free.discard(best)
            self.tracks[best].update(box=o["box"], last=now)
            o["tid"] = best
        self.tracks = {tid: t for tid, t in self.tracks.items() if now - t["last"] <= max_age}


class Evaluator:
    """Keeps the timing state between frames. One per live stream."""

    def __init__(self, trace=False):
        self.trace_on = trace  # keep, per frame, every check of every rule and its values (self.trace)
        self.reset()

    def reset(self):
        self.start = None      # time of the first frame of the stream
        self.last = None       # time of the previous frame
        self.dt = 0.0          # smoothed time between frames
        self.touch = {}        # (person, wrist, class) -> last time the wrist was on it
        self.otouch = {}       # (object id, person) -> [first, last] time a wrist was on that object
        self.near_time = {}    # (object id, person) -> seconds the person stood next to the object
        self.alone_time = {}   # object id -> seconds seen with nobody next to it
        self.history = {}      # person -> [(t, box)] over PRESENCE_BEFORE s
        self.taken_at = {}     # (object id, person) -> (box, owner, left alone): the object when that person
                               # first touched it. Ownership is decided then: whoever carries a bag
                               # stands next to it, so asking later would make the thief its owner.
        self.objects = ObjectTracker()
        self.state = {}        # (rule id, key) -> [first, last] time the condition was on
        self.fired = {}        # rule id -> last alert time
        self.did = {}          # (rule id, step) -> [{who, first, last, box, not, used}]: finished steps of sequences
        self.actors = {}       # key of _ignite / _snatch ("o3") -> the people who did it, in this frame
        self.trace = {}        # last frame: rule id -> {key: [[check, value, need, passed], ...]}
        self._rid = None

    def _note(self, key, checks):
        """record why a rule's condition is on or off for one key (person / object / "all") in this frame."""
        if self.trace_on:
            self.trace.setdefault(self._rid, {})[str(key)] = [
                [name, round(v, 3) if isinstance(v, float) else v, need, bool(ok)] for name, v, need, ok in checks]

    @property
    def gap(self):
        return max(GAP, GAP_FRAMES * self.dt)

    @property
    def memory(self):
        return max(TOUCH_MEMORY, GAP_FRAMES * self.dt)

    # ------------------------------------------------ per-frame bookkeeping
    def _observe(self, persons, objects, now, dt):
        self.objects.update(objects, now, self.memory)
        for i, p in enumerate(persons):
            pid = _pid(p, i)
            h = self.history.setdefault(pid, [])
            h.append((now, p["box"]))
            while h and now - h[0][0] > PRESENCE_BEFORE + self.gap:
                h.pop(0)
            ph = _height(p)
            for w in (L_WRIST, R_WRIST):
                pt = _kp(p, w)
                if not pt:
                    continue
                for o in objects:
                    b = o["box"]
                    pad = max(0.3 * max(b[2] - b[0], b[3] - b[1]), 0.06 * ph)
                    if _near(pt, b, pad):
                        self.touch[(pid, w, o["cls"])] = now
                        st = self.otouch.setdefault((o["tid"], pid), [now, now])
                        st[1] = now
        for o in objects:
            c, nobody = _center(o["box"]), True
            for i, p in enumerate(persons):
                b, pad = p["box"], 0.25 * _height(p)
                if b[0] - pad <= c[0] <= b[2] + pad and b[1] - pad <= c[1] <= b[3] + pad:
                    key = (o["tid"], _pid(p, i))
                    self.near_time[key] = self.near_time.get(key, 0.0) + dt
                    nobody = False
            if nobody:
                self.alone_time[o["tid"]] = self.alone_time.get(o["tid"], 0.0) + dt
        self.touch = {k: t for k, t in self.touch.items() if now - t <= self.memory}
        self.otouch = {k: v for k, v in self.otouch.items() if now - v[1] <= max(self.memory, OWN_TIME * 4)}
        self.history = {k: h for k, h in self.history.items() if h and now - h[-1][0] <= PRESENCE_BEFORE + self.gap}

    def _held(self, pid, wrist, cls, now):
        t = self.touch.get((pid, wrist, cls))
        return t is not None and now - t <= self.memory

    def owner(self, tid, exclude=None):
        """the person who stood next to the object longest (OWN_TIME at least), or None."""
        best, secs = None, OWN_TIME
        for (t, pid), s in self.near_time.items():
            if t == tid and pid != exclude and s >= secs:
                best, secs = pid, s
        return best

    # ------------------------------------------------ the kinds of rules
    def conditions(self, rule, persons, objects, now):
        """keys (person id / object id / 'all') for which the rule's condition is true, with the box to show."""
        k, cls = rule["kind"], rule["object"]
        if k == "object":
            classes = FIRE_CHOICES.get(cls, {cls})
            hits = [o for o in objects if o["cls"] in classes]
            self._note("all", [[f"{cls} seen (detector conf)", max((o["conf"] for o in hits), default=0.0), "", hits]])
            return {"all": hits[0]["box"]} if hits else {}
        if k == "person":
            n = len(persons)
            self._note("all", [["people seen", n, f">= {rule['min_people']}", n >= rule["min_people"]]])
            return {"all": None} if n >= rule["min_people"] else {}
        if k == "ignite":
            return self._ignite(objects, FIRE_CHOICES.get(cls or "fire_or_smoke", FIRE))
        if k == "snatch":
            return self._snatch(cls, persons, objects, now)
        if k == "run":
            return self._run(cls, persons, now)
        if k == "approach":
            return self._approach(cls, persons, now)
        out = {}
        for i, p in enumerate(persons):
            pid = _pid(p, i)
            if k == "hold":
                on = any(self._held(pid, w, cls, now) for w in (L_WRIST, R_WRIST))
            elif k == "raise_object":
                on = any(self._held(pid, w, cls, now) and _raised(p, w) for w in (L_WRIST, R_WRIST))
            else:   # hands_up: one or both wrists above the shoulders
                on = _raised(p, L_WRIST) + _raised(p, R_WRIST) >= (rule.get("hands") or 2)
            if self.trace_on:
                self._note(pid, self._person_checks(k, cls, p, pid, objects, now, rule) + [["rule", on, "", on]])
            if on:
                out[pid] = p["box"]
        return out

    def _person_checks(self, k, cls, p, pid, objects, now, rule):
        """the building blocks of hold / raise_object / hands_up for one person, with their values."""
        out = [["person box (detector conf)", p.get("conf", 0.0), "", True]]
        for name, w in (("left wrist", L_WRIST), ("right wrist", R_WRIST)):
            out.append([f"{name} seen (keypoint conf)", float(p["kpts"][w][2]), f">= {KPT_CONF}", _kp(p, w) is not None])
        if k in ("hold", "raise_object"):
            seen = [o["conf"] for o in objects if o["cls"] == cls]
            out.append([f"{cls} seen (detector conf)", max(seen, default=0.0), "", bool(seen)])
            for name, w in (("left wrist", L_WRIST), ("right wrist", R_WRIST)):
                out.append([f"{name} on {cls} (last {self.memory:.1f}s)", self._held(pid, w, cls, now), "", self._held(pid, w, cls, now)])
        if k in ("raise_object", "hands_up"):
            for name, w in (("left wrist", L_WRIST), ("right wrist", R_WRIST)):
                out.append([f"{name} above shoulder", _raised(p, w), "", _raised(p, w)])
        if k == "hands_up":
            n = _raised(p, L_WRIST) + _raised(p, R_WRIST)
            out.append(["hands raised", n, f">= {rule.get('hands') or 2}", n >= (rule.get("hands") or 2)])
        return out

    def _box_at(self, pid, t):
        """the person's box at the history entry closest to time t (None if no entry within half a window)."""
        h = self.history.get(pid) or []
        if not h:
            return None, None
        ht, hb = min(h, key=lambda e: abs(e[0] - t))
        return (ht, hb) if abs(ht - t) <= max(0.5, 2 * self.dt) else (None, None)

    def _holding(self, pid, cls, now):
        return not cls or any(self._held(pid, w, cls, now) for w in (L_WRIST, R_WRIST))

    def _run(self, cls, persons, now):
        """moving fast: centre speed >= RUN_SPEED heights / s over the last RUN_WINDOW s (and holding cls, if any)."""
        out = {}
        for i, p in enumerate(persons):
            pid = _pid(p, i)
            t0, b0 = self._box_at(pid, now - RUN_WINDOW)
            if t0 is None or now - t0 < 0.4:
                self._note(pid, [["seconds of track history", 0.0 if t0 is None else now - t0, ">= 0.4", False]])
                continue
            speed = _dist(_center(b0), _center(p["box"])) / _height(p) / (now - t0)
            holding = self._holding(pid, cls, now)
            checks = [["speed (body heights / s)", speed, f">= {RUN_SPEED}", speed >= RUN_SPEED]]
            if cls:
                checks.append([f"wrist on {cls}", holding, "", holding])
            self._note(pid, checks)
            if speed >= RUN_SPEED and holding:
                out[pid] = p["box"]
        return out

    def _approach(self, cls, persons, now):
        """person A closes in on person B: their distance (in heights) dropped by APPROACH_DROP within
        APPROACH_WINDOW s, they are within APPROACH_NEAR now, and A moved more towards B than B towards A."""
        out = {}
        ids = [(_pid(p, i), p) for i, p in enumerate(persons)]
        for a, pa in ids:
            if not self._holding(a, cls, now):
                self._note(a, [[f"wrist on {cls}", False, "", False]])
                continue
            ta, ba = self._box_at(a, now - APPROACH_WINDOW)
            if ta is None:
                self._note(a, [[f"track history {APPROACH_WINDOW}s back", False, "", False]])
                continue
            best = None
            for b, pb in ids:
                if b == a:
                    continue
                tb, bb = self._box_at(b, ta)
                if tb is None:
                    continue
                h = (_height(pa) + _height(pb)) / 2
                before = _dist(_center(ba), _center(bb)) / h
                now_d = _dist(_center(pa["box"]), _center(pb["box"])) / h
                a_moved = _dist(_center(ba), _center(pa["box"]))
                b_moved = _dist(_center(bb), _center(pb["box"]))
                checks = [["other person", b, "", True],
                          ["distance drop (heights)", before - now_d, f">= {APPROACH_DROP}", before - now_d >= APPROACH_DROP],
                          ["distance now (heights)", now_d, f"<= {APPROACH_NEAR}", now_d <= APPROACH_NEAR],
                          ["moved more than the other", a_moved > b_moved, "", a_moved > b_moved]]
                if cls:
                    checks.append([f"wrist on {cls}", True, "", True])
                if best is None or before - now_d > best[0]:
                    best = (before - now_d, checks)
                if before - now_d >= APPROACH_DROP and now_d <= APPROACH_NEAR and a_moved > b_moved:
                    out[a] = pa["box"]
                    best = (float("inf"), checks)
                    break
            if best:
                self._note(a, best[1])
            elif len(ids) < 2:
                self._note(a, [["another person in view", False, "", False]])
        return out

    def _ignite(self, objects, classes=FIRE):
        """fire / smoke that appeared (not there when the stream started) where
        someone was: a person's box near the fire's first box, at any moment
        from PRESENCE_BEFORE s before the fire was first seen until now."""
        out = {}
        for o in objects:
            if o["cls"] not in classes:
                continue
            t = self.objects.tracks.get(o["tid"])
            if not t or t["first"] - self.start < STREAM_SETTLE:
                self._note(f"o{o['tid']}", [[f"{o['cls']} seen (detector conf)", o["conf"], "", True],
                                            ["appeared after the stream settled", False, f">= {STREAM_SETTLE}s", False]])
                continue
            fb = t["first_box"]
            for pid, hist in self.history.items():
                if any(t["first"] - PRESENCE_BEFORE <= ht and _box_gap(hb, fb) <= 0.5 * max(1.0, hb[3] - hb[1])
                       for ht, hb in hist):
                    out[f"o{o['tid']}"] = o["box"]
                    self.actors.setdefault(f"o{o['tid']}", set()).add(pid)
            self._note(f"o{o['tid']}", [[f"{o['cls']} seen (detector conf)", o["conf"], "", True],
                                        ["appeared after the stream settled", t["first"] - self.start >= STREAM_SETTLE, "", True],
                                        ["a person was at that spot", f"o{o['tid']}" in out, "", f"o{o['tid']}" in out]])
        return out

    def _snatch(self, cls, persons, objects, now):
        """someone takes an object that is not theirs and carries it away: a
        wrist of person P on the object, then the object travels SNATCH_MOVE x
        P's height from where P took it, while P still holds it. Not theirs =
        it has an owner who is not P (someone who stood next to it longest), or
        it was left alone for OWN_TIME before P came."""
        out, by_id = {}, {_pid(p, i): p for i, p in enumerate(persons)}
        for o in objects:
            if o["cls"] != cls:
                continue
            for (tid, pid), (first, last) in self.otouch.items():
                if tid != o["tid"] or now - last > self.memory or pid not in by_id or (tid, pid) not in self.taken_at:
                    continue
                start, owner, left = self.taken_at[(tid, pid)]
                if owner == pid or (owner is None and not left):
                    continue
                moved = _dist(_center(start), _center(o["box"])) / _height(by_id[pid])
                self._note(f"o{tid}", [[f"{cls} seen (detector conf)", o["conf"], "", True],
                                       ["taken by", pid, "", True],
                                       ["not theirs (owner)", owner if owner is not None else "left alone", "", True],
                                       ["moved since taken (heights)", moved, f">= {SNATCH_MOVE}", moved >= SNATCH_MOVE]])
                if moved >= SNATCH_MOVE:
                    out[f"o{tid}"] = o["box"]
                    self.actors.setdefault(f"o{tid}", set()).add(pid)
        return out

    # ------------------------------------------------ sequences
    def _on_since(self, sk, now):
        """the condition `sk` is on in this frame -> [since when, now] (gaps shorter than self.gap are bridged)."""
        st = self.state.get(sk)
        if st is None or now - st[1] > self.gap:
            st = [now, now]
        else:
            st[1] = now
        self.state[sk] = st
        return st

    def _step_keys(self, step, i, persons, objects, now):
        """[(who, not_who, box)] for whom step i is true now. who = None: nobody in particular (an object in view,
        a number of people); not_who: it cannot be this person (who is also the timing key)."""
        if step["kind"] == "person" and step["min_people"] == 1:
            people = [(_pid(p, n), p["box"]) for n, p in enumerate(persons)]
            self._note("all", [["people seen", len(people), ">= 1", bool(people)]])
            # first: that person goes on to the next steps. Later: someone else who comes into view.
            return [(pid, None, box) if i == 0 else (None, pid, box) for pid, box in people]
        self.actors = {}
        out = []
        for key, box in self.conditions(step, persons, objects, now).items():
            if key == "all":
                out.append((None, None, box))
            elif key in self.actors:
                out += [(pid, None, box) for pid in self.actors[key]]
            else:
                out.append((key, None, box))
        return out

    def _chains(self, rule, upto):
        """the ways steps 0..upto-1 happened in order: [(who or None, time of the first step, last act)].
        In order = each step starts after the one before it started, at most `window` s after it ended."""
        chains = [(a["who"], a["first"], a) for a in self.did.get((rule["id"], 0), [])]
        for i in range(1, upto):
            longer = []
            for a in self.did.get((rule["id"], i), []):
                for who, start, prev in chains:
                    if not (prev["first"] < a["first"] <= prev["last"] + rule["window"]):
                        continue
                    if who is not None and (a["who"] not in (None, who) or a["not"] == who):
                        continue
                    longer.append((a["who"] if who is None else who, start, a))
            chains = longer
        return chains

    def _sequence(self, rule, persons, objects, now):
        """-> (the chain that is complete now or None, progress 0..1). Every step is timed on its own, whether or
        not the steps before it happened; _chains then looks for finished steps in the right order."""
        rid, steps, trace = rule["id"], rule["steps"], []
        going = {}                                       # (step, who) -> how far it is towards its duration
        longest = max(s["duration"] for s in steps)
        for i, step in enumerate(steps):
            self._rid = (rid, i)
            acts = self.did.setdefault((rid, i), [])
            for who, not_who, box in self._step_keys(step, i, persons, objects, now):
                first, last = self._on_since((rid, i, who, not_who), now)
                going[(i, who)] = max(going.get((i, who), 0.0), min(1.0, (last - first) / step["duration"]) if step["duration"] else 1.0)
                if last - first < step["duration"]:
                    continue
                act = next((a for a in acts if (a["who"], a["not"], a["first"]) == (who, not_who, first)), None)
                if act is None:
                    act = {"who": who, "not": not_who, "first": first, "used": False}
                    acts.append(act)
                act.update(last=now, box=box)
            self.did[(rid, i)] = [a for a in acts if now - a["last"] <= rule["window"] + longest + self.gap]
            trace.append(self.trace.pop((rid, i), {}))
        self._rid = rid
        n = len(steps)
        # the last step may finish a moment before a step it followed is long enough to count
        done = next((c for c in self._chains(rule, n) if not c[2]["used"] and now - c[2]["last"] <= longest), None)
        best, behind = 0.0, {}                           # behind: who (None = nobody yet) -> steps done
        for k in range(1, n + 1):
            for who, _start, act in self._chains(rule, k):
                if k == n or now - act["last"] <= rule["window"]:
                    behind[who] = k
                    best = max(best, float(k))
        for (i, who), part in going.items():
            if i < n and (i == 0 or max(behind.get(who, 0), behind.get(None, 0)) == i
                          or (who is None and i in behind.values())):
                best = max(best, i + part)
        if self.trace_on:
            self._note_sequence(rule, persons, trace, behind)
        return done, min(1.0, best / n)

    def _note_sequence(self, rule, persons, trace, behind):
        """per person: the steps already done, then the checks of the step they are at."""
        n = len(rule["steps"])
        for pid in [_pid(p, i) for i, p in enumerate(persons)] or ["all"]:
            k = max(behind.get(pid, 0), behind.get(None, 0))
            checks = [[f"step {i + 1} done", True, "", True] for i in range(k)]
            if k < n:
                here = trace[k]
                own = here.get(str(pid))
                for c in own if own is not None else [c for key, cs in here.items() if key[0] in "ao" for c in cs]:
                    if c[0] != "rule":
                        checks.append([f"step {k + 1}: {c[0]}", *c[1:]])
                checks.append([f"step {k + 1} done", False, "", False])
            self._note(pid, checks)

    # ------------------------------------------------ one frame
    def step(self, rules, persons, objects, now):
        """-> (alerts, progress): alerts that fire now, and per rule how far
        (0..1) its condition is towards `duration`."""
        if self.start is None:
            self.start = now
        d = 0.0
        if self.last is not None and now > self.last:
            d = now - self.last
            self.dt = d if not self.dt else 0.7 * self.dt + 0.3 * d
        self.last = now
        objects = [dict(o) for o in objects]          # tracker ids are added to copies
        self._observe(persons, objects, now, min(d, self.gap))
        # where each object was when each person first touched it ("moved since")
        for key, (first, last) in self.otouch.items():
            if first == now and key not in self.taken_at:
                box = next((o["box"] for o in objects if o.get("tid") == key[0]), None)
                if box:
                    self.taken_at[key] = (box, self.owner(key[0]), self.alone_time.get(key[0], 0.0) >= OWN_TIME)
        self.taken_at = {k: v for k, v in self.taken_at.items() if k in self.otouch}
        alerts, progress = [], {}
        self.trace = {}
        for r in rules:
            best = 0.0
            self._rid = r["id"]
            if r["kind"] == "sequence":
                chain, best = self._sequence(r, persons, objects, now)
                if chain and now - self.fired.get(r["id"], -1e9) >= r["cooldown"]:
                    who, start, act = chain
                    act["used"] = True                   # one alert for each time the last step is done
                    self.fired[r["id"]] = now
                    alerts.append({"rule": r["id"], "kind": r["kind"], "object": "", "description": r["description"],
                                   "label": r["label"], "text": r["text"], "person": who, "box": act["box"],
                                   "since": start})
                progress[r["id"]] = round(best, 2)
                continue
            for key, box in self.conditions(r, persons, objects, now).items():
                st = self._on_since((r["id"], key), now)
                held = st[1] - st[0]
                best = max(best, min(1.0, held / r["duration"]) if r["duration"] > 0 else 1.0)
                if held >= r["duration"] and now - self.fired.get(r["id"], -1e9) >= r["cooldown"]:
                    self.fired[r["id"]] = now
                    alerts.append({"rule": r["id"], "kind": r["kind"], "object": r["object"],
                                   "description": r["description"], "label": r["label"], "text": r["text"],
                                   "person": key if not str(key).startswith("o") and key != "all" else None,
                                   "box": box})
            progress[r["id"]] = round(best, 2)
        # forget conditions that went away long ago
        self.state = {k: v for k, v in self.state.items() if now - v[1] <= self.gap}
        ids = {r["id"] for r in rules}
        self.did = {k: v for k, v in self.did.items() if k[0] in ids}
        return alerts, progress
