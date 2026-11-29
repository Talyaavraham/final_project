import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "nlu"))
import import_people as ip  # noqa: E402


def row(text, meant, obj="", hands="", people="", who="נועה"):
    return {"מי כתב": who, "המשפט, במילים שלך": text, "מה התכוונת": meant, "איזה חפץ (אם יש)": obj,
            "כמה ידיים (רק ל'מרים ידיים')": hands, "כמה אנשים (רק ל'כמה אנשים')": people, "הערות": ""}


def test_convert():
    recs, skipped = ip.convert([
        row("תודיע לי אם מישהו שולף סכין", "מרים חפץ", "סכין"),
        row("כולם מרימים ידיים", "מרים ידיים", hands="שתי ידיים"),
        row("יותר מ 3 אנשים", "כמה אנשים", people="3"),
        row("מישהו עם חרב", "מחזיק חפץ", "חפץ אחר"),
        row("מישהו נראה חשוד", "משהו אחר (המערכת לא יודעת)"),
        row("מישהו לוקח", "חוטף / לוקח חפץ"),          # no object: skipped
        row("מישהו לוקח חבילה מהדלת", "מרים חפץ", "חבילה\\"),  # an object typed by hand: refuse
        row("", "")])
    assert [(r["kind"], r["object"], r["hands"]) for r in recs] == [
        ("raise_object", "knife", 0), ("hands_up", "", 2), ("person", "", 0), ("none", "", 0), ("none", "", 0), ("none", "", 0)]
    assert recs[2]["min_people"] == 3 and len(skipped) == 1
