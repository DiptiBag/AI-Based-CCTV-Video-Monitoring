from datetime import date, datetime, timedelta

from app.analytics.breaks import session_breaks
from app.analytics.engine import (DEPARTURE, GROUP_DISCUSSION, INTERACTION, MOVEMENT, PHONE, STANDING, Obs,
                                  RuleConfig, RuleEngine)
from app.analytics.schedule import WorkSchedule

D = date(2026, 11, 26)
STEP = 30


def T(h, m=0, s=0):
    return datetime(D.year, D.month, D.day, h, m, s)


def test_sessions_and_lunch():
    sc = WorkSchedule()
    assert sc.session_of(T(9, 29)) is None
    assert sc.session_of(T(9, 30)) == "morning"
    assert sc.session_of(T(13, 29, 59)) == "morning"
    assert sc.session_of(T(13, 30)) is None and sc.session_of(T(13, 45)) is None
    assert sc.session_of(T(14, 0)) == "afternoon"
    assert sc.session_of(T(18, 30)) is None
    assert sc.next_active_after(T(13, 40)) == T(14, 0)
    pieces = sc.clip(T(13, 20), T(14, 10))
    assert [(p[0], p[1], p[2]) for p in pieces] == [("morning", T(13, 20), T(13, 30)), ("afternoon", T(14), T(14, 10))]


def test_break_excess_per_session_and_lunch_ignored():
    sc = WorkSchedule()
    # morning: 10 + 12 min = 22 -> excess 7 ; lunch overlap ignored; afternoon 14 min -> no excess
    iv = [(T(10, 0), T(10, 10)), (T(11, 0), T(11, 12)),
          (T(13, 20), T(14, 5)),          # 10 min morning + 5 min afternoon (lunch 30 min dropped)
          (T(15, 0), T(15, 9))]
    b = session_breaks(iv, sc)
    assert b["morning"].taken_s == (10 + 12 + 10) * 60
    assert b["morning"].excess_s == (32 - 15) * 60
    assert b["afternoon"].taken_s == (5 + 9) * 60
    assert b["afternoon"].excess_s == 0 and b["afternoon"].exceeded_at is None
    # allowance crossed during second interval: 10 min used, 5 min more -> 11:05
    assert b["morning"].exceeded_at == T(11, 5)


def run(engine, timeline, step=None):
    step = step or engine.sample_s
    """timeline: list of (start, end, Obs-list-factory)."""
    events = []
    t = timeline[0][0]
    end = timeline[-1][1]
    while t <= end:
        for a, b, fn in timeline:
            if a <= t < b:
                obs, exp, ins = fn(t)
                break
        else:
            obs, exp, ins = [], {}, set()
        events += engine.step(t, obs, exp, ins)
        t += timedelta(seconds=step)
    return events


def test_departure_is_captured_as_soon_as_the_absence_is_confirmed():
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    away = [Obs("E1", "E1", "C2C", False)]
    assert e.step(T(10), away, {"E1": "C2C"}, set()) == []
    triggered = e.step(T(10, 0, 1), away, {"E1": "C2C"}, set())
    assert [event.phase for event in triggered] == ["trigger"]
    assert triggered[0].kind == DEPARTURE
    assert triggered[0].info.start == T(10)
    assert 0 < triggered[0].info.duration_s < 120
    for duration_s in (30, 119, 121, 180):
        engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
        observation = lambda t: ([Obs("E1", "E1", "C2C", False)], {"E1": "C2C"}, set())
        events = run(engine, [(T(10), T(10) + timedelta(seconds=duration_s + 1), observation)])
        triggers = [event for event in events if event.phase == "trigger" and event.kind == DEPARTURE]
        assert triggers and triggers[0].info.duration_s < 120


def test_standing_and_movement_are_captured_before_two_minutes():
    standing = Obs("T1", None, None, True)
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    assert e.step(T(11), [standing], {}, set()) == []
    triggered = e.step(T(11, 0, 1), [standing], {}, set())
    assert [event.phase for event in triggered] == ["trigger"]
    assert triggered[0].kind == STANDING and 0 < triggered[0].info.duration_s < 120

    moving = Obs("T1", None, None, True, moving=True)
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    assert e.step(T(11), [moving], {}, set()) == []
    assert e.step(T(11, 0, 2), [moving], {}, set()) == []
    triggered = e.step(T(11, 0, 4), [moving], {}, set())
    assert [event.phase for event in triggered] == ["trigger"]
    assert triggered[0].kind == MOVEMENT and 3 < triggered[0].info.duration_s < 120
    for kind, obs in ((STANDING, standing), (MOVEMENT, moving)):
        for duration_s in (15, 119, 121):
            engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
            observation = lambda t, sample=obs: ([sample], {}, set())
            events = run(engine, [(T(11), T(11) + timedelta(seconds=duration_s + 1), observation)])
            triggers = [event for event in events if event.phase == "trigger"]
            assert triggers and all(event.kind == kind for event in triggers)
            assert triggers[0].info.duration_s < 120
    seated = lambda t: ([Obs("T1", None, None, False)], {}, set())
    assert run(RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1),
               [(T(11), T(11) + timedelta(seconds=180), seated)]) == []


def test_phone_usage_requires_phone_and_standing_for_more_than_two_minutes():
    for duration_s, should_trigger in ((120, False), (121, True)):
        e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
        observation = lambda t: ([Obs("T1", None, None, True, phone=True)], {}, set())
        events = run(e, [(T(11), T(11) + timedelta(seconds=duration_s + 1), observation)])
        triggers = [event for event in events if event.phase == "trigger"]
        assert bool(triggers) is should_trigger
        assert all(event.kind == PHONE for event in events)
        if should_trigger:
            assert triggers[0].info.duration_s > 120
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    sitting_phone = lambda t: ([Obs("T1", None, None, False, phone=True)], {}, set())
    assert run(e, [(T(11), T(11) + timedelta(seconds=303), sitting_phone)]) == []


def test_interaction_and_group_discussion_use_explicit_temporal_classification():
    for kind, keys in ((INTERACTION, ("T1", "T2")),
                       (GROUP_DISCUSSION, ("T1", "T2", "T3"))):
        for duration_s, should_trigger in ((60, False), (119, False), (120, False), (121, True), (180, True)):
            e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                           enabled_kinds=(INTERACTION, GROUP_DISCUSSION))

            def observation(t):
                obs = [Obs(key, None, None, True, interaction=kind, participants=keys) for key in keys]
                return obs, {}, set()

            events = run(e, [(T(11), T(11) + timedelta(seconds=duration_s + 1), observation)])
            triggered = [event for event in events if event.phase == "trigger"]
            assert bool(triggered) is should_trigger, (kind, duration_s, events)
            assert all(event.kind == kind for event in triggered)
            if should_trigger:
                assert {event.subject.key for event in triggered} == set(keys)
                assert all(event.info.duration_s > 120 for event in triggered)
            else:
                assert triggered == []


def test_long_interruption_resets_conversation_duration():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    keys = ("T1", "T2")
    events = []
    for second in range(91):
        events.extend(engine.step(T(11) + timedelta(seconds=second), [
            Obs(key, None, None, True, interaction=INTERACTION, participants=keys) for key in keys
        ]))
    for second in range(91, 130):
        events.extend(engine.step(T(11) + timedelta(seconds=second), []))
    for second in range(130, 262):
        events.extend(engine.step(T(11) + timedelta(seconds=second), [
            Obs(key, None, None, True, interaction=INTERACTION, participants=keys) for key in keys
        ]))

    triggers = [event for event in events if event.phase == "trigger"]
    assert len(triggers) == 2
    assert {event.info.start for event in triggers} == {T(11) + timedelta(seconds=130)}
    assert all(event.info.duration_s > 120 for event in triggers)


def test_conversation_timer_continues_across_a_chunk_boundary():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    keys = ("T1", "T2")
    triggers = []
    for start, end in ((0, 61), (61, 122)):
        for second in range(start, end):
            events = engine.step(T(11) + timedelta(seconds=second), [
                Obs(key, None, None, True, interaction=INTERACTION, participants=keys) for key in keys
            ])
            triggers.extend(event for event in events if event.phase == "trigger")

    assert len(triggers) == 2
    assert {event.info.start for event in triggers} == {T(11)}
    assert all(event.info.duration_s > 120 for event in triggers)


def test_conversation_only_engine_ignores_standing():
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1, enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    standing = lambda t: ([Obs("T1", None, None, True)], {}, set())
    assert run(e, [(T(11), T(11) + timedelta(seconds=60), standing)]) == []
    talking = lambda t: ([
        Obs("T1", None, None, True, interaction=INTERACTION, participants=("T1", "T2")),
        Obs("T2", None, None, True, interaction=INTERACTION, participants=("T1", "T2")),
    ], {}, set())
    triggered = [event for event in run(e, [(T(11), T(11) + timedelta(seconds=122), talking)])
                 if event.phase == "trigger"]
    assert len(triggered) == 2 and {event.kind for event in triggered} == {INTERACTION}


def test_conversation_engine_rejects_seated_and_moving_participants():
    for standing, moving in ((False, False), (True, True)):
        engine = RuleEngine(
            RuleConfig(), WorkSchedule(), sample_s=1,
            enabled_kinds=(INTERACTION, GROUP_DISCUSSION),
        )
        keys = ("T1", "T2")

        def falsely_classified(t):
            obs = [
                Obs(key, None, None, standing, moving=moving,
                    interaction=INTERACTION, participants=keys)
                for key in keys
            ]
            return obs, {}, set()

        events = run(engine, [
            (T(11), T(11) + timedelta(seconds=123), falsely_classified)
        ])
        assert not [event for event in events if event.phase == "trigger"]


def test_departure_closes_at_the_observed_workstation_return():
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    away = lambda t: ([Obs("E1", "E1", "C2C", False)], {"E1": "C2C"}, set())
    seated = lambda t: ([Obs("E1", "E1", "C2C", False)], {"E1": "C2C"}, {"E1"})
    returned_at = T(10) + timedelta(seconds=122)
    events = run(e, [(T(10), returned_at, away),
                     (returned_at, returned_at + timedelta(seconds=1), seated)])
    departure_events = [event for event in events if event.kind == DEPARTURE]
    assert [event.phase for event in departure_events] == ["trigger", "close"]
    assert 0 < departure_events[0].info.duration_s < 120
    assert departure_events[1].info.end == returned_at
    assert departure_events[1].info.duration_s == 122


def test_mapped_workstation_is_required_and_lunch_is_excluded():
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    standing = lambda t: ([Obs("E1", "E1", "C2C", False)], {}, set())
    assert run(e, [(T(10), T(10) + timedelta(seconds=400), standing)]) == []

    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    phone = lambda t: ([Obs("T1", None, None, True, phone=True)], {}, set())
    events = run(e, [(T(13, 28), T(13, 30) + timedelta(seconds=1), phone)])
    assert events == []

    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1)
    outside_hours = lambda t: ([Obs("T1", None, None, True, phone=True)], {}, set())
    assert run(e, [(T(7), T(9, 20), outside_hours)]) == []


def test_rekey_and_checkpoint_roundtrip():
    e = RuleEngine(RuleConfig(standing_limit_s=600), WorkSchedule(), sample_s=STEP)
    early = []
    for i in range(6):
        early += e.step(T(10) + timedelta(seconds=30 * i),
                        [Obs("T5", None, None, True, interaction=INTERACTION, participants=("T5", "T8"))])
    assert [x.phase for x in early if x.kind == INTERACTION] == ["trigger"]
    rel, orphans = e.rekey("T5", "E9", "E9", "DIALER")
    assert rel and not orphans and "E9" in e.subjects and "T5" not in e.subjects
    d = e.to_dict()
    e2 = RuleEngine(RuleConfig(standing_limit_s=600), WorkSchedule(), sample_s=STEP)
    e2.load_dict(d)
    # Already triggered before checkpoint; further samples should not re-trigger.
    later = []
    for i in range(6, 10):
        later += e2.step(T(10) + timedelta(seconds=30 * i),
                         [Obs("E9", "E9", "DIALER", True, interaction=INTERACTION, participants=("E9", "T8"))])
    assert [x.phase for x in later if x.kind == INTERACTION] == []
    assert e2.subjects["E9"].eps[INTERACTION].triggered is True
    assert e2.subjects["E9"].eps[INTERACTION].start == T(10)
