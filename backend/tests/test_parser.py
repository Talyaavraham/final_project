from query_parser import parse, parse_rules


def test_english_subject_first():
    p = parse_rules("find a man in a red shirt walking with a dog")
    assert p["objects"] == ["person", "dog"]
    assert p["colors"] == ["red"]
    assert p["actions"] == ["walking"]
    assert p["timeRange"] is None
    assert p["unknown"] == [] and p["semantic"] == ""


def test_hebrew_with_prefixes():
    p = parse_rules("מצא איש שרץ עם הכלב")
    assert p["objects"] == ["person", "dog"]
    assert p["actions"] == ["running"]


def test_riding_adds_person():
    p = parse_rules("someone riding a bicycle")
    assert p["objects"][0] == "person" and "bicycle" in p["objects"]


def test_time_ranges():
    assert parse_rules("cars between 0:10 and 1:30")["timeRange"] == [10, 90]
    assert parse_rules("cars after 2:00")["timeRange"] == [120, None]
    assert parse_rules("כלב לפני 1:00")["timeRange"] == [0, 60]
    assert parse_rules("a bus at 1:30")["timeRange"] == [85, 95]


def test_unknown_words_become_semantic_query():
    p = parse_rules("a woman with a stroller")
    assert p["objects"] == ["person"]
    assert "stroller" in p["unknown"]
    assert p["semantic"] == "a woman with a stroller"


def test_parse_runs_locally():
    import query_parser
    assert parse("a red car")["source"] == "rules"
    assert not hasattr(query_parser, "parse_llm")      # no outside API


def test_game_classes_hebrew_and_english():
    p = parse_rules("דמות ליד עץ ושמש")
    assert p["objects"] == ["character", "tree", "sun"]
    assert p["colors"] == []
    p = parse_rules("the player under the sun")
    assert p["objects"] == ["character", "sun"]


def test_person_falls_back_to_character_when_video_has_no_person():
    p = parse_rules("איש רץ", classes=["character", "tree", "fruit"])
    assert p["objects"] == ["character"]
    assert p["actions"] == ["running"]
    # a video with real people keeps "person"
    assert parse_rules("איש רץ", classes=["person", "dog"])["objects"] == ["person"]
    assert parse_rules("איש רץ")["objects"] == ["person"]


def test_colour_binds_to_the_object_next_to_it():
    # Hebrew: adjective after the noun
    p = parse_rules("דמות ליד עץ עם תפוח אדום")
    assert p["objects"] == ["fruit", "character", "tree"] and p["colors"] == ["red"]
    # English: adjective before the noun
    p = parse_rules("a character next to a yellow fruit")
    assert p["objects"] == ["fruit", "character"] and p["colors"] == ["yellow"]
    # colour of the subject itself stays as is
    p = parse_rules("red car next to a bus")
    assert p["objects"] == ["car", "bus"]


def test_security_classes_are_objects_when_the_video_has_them():
    q = parse_rules("a person with a gun", classes=["person", "gun", "car"])
    assert q["objects"] == ["person", "gun"] and q["unknown"] == []
    q = parse_rules("אדם עם סכין", classes=["person", "knife"])
    assert q["objects"] == ["person", "knife"]
    assert parse_rules("fire", classes=["fire"])["objects"] == ["fire"]


def test_absent_security_class_becomes_a_clip_question():
    q = parse_rules("a person with a gun", classes=["person", "car"])
    assert q["objects"] == ["person"]
    assert q["unknown"] == ["gun"] and q["semantic"] == "a person with a gun"
    # the only thing asked for is an event class the index does not have -> a scene question
    q = parse_rules("fire", classes=["person"])
    assert q["objects"] == [] and q["semantic"] == "fire" and q["unknown"] == ["fire"]
    q = parse_rules("שריפה", classes=["person", "car"])
    assert q["objects"] == [] and q["semantic"] == "fire"       # CLIP reads English
    q = parse_rules("אדם בחולצה אדומה עם סכין", classes=["person"])
    assert q["objects"] == ["person"] and q["semantic"] == "a red person with a knife"
    # a COCO class the detector did not see is simply not there
    q = parse_rules("a dog", classes=["person"])
    assert q["objects"] == ["dog"] and q["semantic"] == ""


def test_actor_and_coloured_reference_are_different_objects():
    # the person walks, the car is white ("someone walking next to the white car")
    for text in ("תמצא מישהו שהולך ליד הרכב הלבן", "a person walking next to the white car",
                 "תמצא משהו שהולך ליד הרכב הלבן"):        # "משהו" + an action of a person = someone
        p = parse_rules(text)
        assert p["objects"] == ["person", "car"], text
        assert p["colors"] == [] and p["object_colors"] == {"car": ["white"]} and p["actions"] == ["walking"], text
        assert p["semantic"] == "", text                     # "ליד" / "next" are not unknown words
    # without an action the colour still makes its object the subject
    assert parse_rules("red car next to a bus")["object_colors"] == {}


def test_direction_zone_and_dwell():
    p = parse_rules("a red car driving to the left")
    assert p["objects"] == ["car"] and p["colors"] == ["red"]
    assert set(p["actions"]) == {"moving", "going left"} and p["unknown"] == []
    assert parse_rules("רכב נוסע ימינה")["actions"] == ["moving", "going right"]
    # where it is, not where it goes
    assert parse_rules("a person on the right side")["actions"] == ["on the right"]
    assert parse_rules("אדם בצד שמאל")["actions"] == ["on the left"]
    assert parse_rules("כלב במרכז")["actions"] == ["in the center"]
    # how long it stays: a number of seconds, and its words never reach CLIP
    p = parse_rules("a person standing for more than 30 seconds")
    assert p["minDuration"] == 30 and p["actions"] == ["parked"]
    assert p["unknown"] == [] and p["semantic"] == ""
    assert parse_rules("אדם עומד יותר מ-2 דקות")["minDuration"] == 120
    assert parse_rules("רכב חונה יותר מדקה")["minDuration"] == 60
    assert parse_rules("a car at least 1.5 minutes")["minDuration"] == 90
    # a video timestamp is still a time window, not a duration
    p = parse_rules("cars after 2:00")
    assert p["minDuration"] is None and p["timeRange"] == [120, None]


def test_theft_question_shows_the_people():
    for text in ("מצא משהו שגונב מהחנות", "מישהו גונב", "someone stealing from the store"):
        r = parse(text, None)
        assert r["objects"] == ["person"] and r.get("unsupported") == "theft" and r["unknown"] == [], text


def test_someone_with_an_unknown_verb_is_a_person():
    r = parse("משהו שמסתובב", None)
    assert r["objects"] == ["person"] and r.get("unsupported") is None


def test_request_words_are_not_unknown_words():
    # "תחפש ילד" answered "לא הבנתי: תחפש" and found nothing, while "תמצא ילד" worked (2026-11-29)
    want = parse_rules("תמצא ילד")
    assert want["objects"] == ["person"] and want["unknown"] == [] and want["semantic"] == ""
    for text in ("תחפש ילד", "תחפשי ילד", "חפש ילד", "תמצאי ילד", "תראי לי ילד", "אני רוצה למצוא ילד",
                 "אפשר לחפש ילד בבקשה", "search for a child", "look for a child", "can you find a child please"):
        p = parse_rules(text)
        assert (p["objects"], p["unknown"], p["semantic"]) == (["person"], [], ""), text
