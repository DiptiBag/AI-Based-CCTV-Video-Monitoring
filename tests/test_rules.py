from datetime import date, datetime, timedelta

from app.analytics.breaks import session_breaks
from app.analytics.engine import (CONVERSATION_MEMBER_MIN_S, DEPARTURE, GROUP_DISCUSSION, INTERACTION, MOVEMENT,
                                  PHONE, QUALIFYING_LIMIT_S, STANDING, Obs, RuleConfig, RuleEngine)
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


def test_standing_alone_requires_more_than_ten_minutes_while_movement_stays_immediate():
    assert QUALIFYING_LIMIT_S == 600
    standing = Obs("T1", None, None, True)
    for duration_s, should_trigger in ((120, False), (599, False), (600, False), (601, True), (660, True)):
        engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1, enabled_kinds=(STANDING,))
        observation = lambda t, sample=standing: ([sample], {}, set())
        events = run(engine, [(T(11), T(11) + timedelta(seconds=duration_s + 1), observation)])
        triggers = [event for event in events if event.phase == "trigger"]
        assert bool(triggers) is should_trigger, duration_s
        assert all(event.kind == STANDING for event in triggers)
        if should_trigger:
            assert triggers[0].info.duration_s > 600

    moving = Obs("T1", None, None, True, moving=True)
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1, enabled_kinds=(MOVEMENT,))
    assert e.step(T(11), [moving], {}, set()) == []
    assert e.step(T(11, 0, 2), [moving], {}, set()) == []
    triggered = e.step(T(11, 0, 4), [moving], {}, set())
    assert [event.phase for event in triggered] == ["trigger"]
    assert triggered[0].kind == MOVEMENT and 3 < triggered[0].info.duration_s < 120
    seated = lambda t: ([Obs("T1", None, None, False)], {}, set())
    assert run(RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1, enabled_kinds=(STANDING,)),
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
        for duration_s, should_trigger in ((120, False), (599, False), (600, False), (601, True), (660, True)):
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
                assert all(event.info.duration_s > 600 for event in triggered)
            else:
                assert triggered == []


def test_ten_minute_gate_at_real_sampling_rate_uses_cctv_time():
    # 2 fps sampling: exactly 600.0 s never qualifies, 600.5 s (ten minutes and a moment) does.
    keys = ("T1", "T2")
    for samples, should_trigger in ((1201, False), (1202, True)):
        engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=0.5,
                            enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
        triggers = []
        for index in range(samples):
            ts = T(11) + timedelta(seconds=index * 0.5)
            triggers += [e for e in engine.step(ts, _talk(keys)) if e.phase == "trigger"]
        assert bool(triggers) is should_trigger
        if should_trigger:
            assert all(e.info.duration_s == 600.5 and e.info.start == T(11) for e in triggers)


def test_long_interruption_resets_conversation_duration():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    keys = ("T1", "T2")
    events = []
    for second in range(301):
        events.extend(engine.step(T(11) + timedelta(seconds=second), [
            Obs(key, None, None, True, interaction=INTERACTION, participants=keys) for key in keys
        ]))
    for second in range(301, 340):
        events.extend(engine.step(T(11) + timedelta(seconds=second), []))
    for second in range(340, 942):
        events.extend(engine.step(T(11) + timedelta(seconds=second), [
            Obs(key, None, None, True, interaction=INTERACTION, participants=keys) for key in keys
        ]))

    triggers = [event for event in events if event.phase == "trigger"]
    assert len(triggers) == 2
    assert {event.info.start for event in triggers} == {T(11) + timedelta(seconds=340)}
    assert all(event.info.duration_s > 600 for event in triggers)


def test_conversation_timer_continues_across_a_chunk_boundary():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    keys = ("T1", "T2")
    triggers = []
    for start, end in ((0, 301), (301, 602)):
        for second in range(start, end):
            events = engine.step(T(11) + timedelta(seconds=second), [
                Obs(key, None, None, True, interaction=INTERACTION, participants=keys) for key in keys
            ])
            triggers.extend(event for event in events if event.phase == "trigger")

    assert len(triggers) == 2
    assert {event.info.start for event in triggers} == {T(11)}
    assert all(event.info.duration_s > 600 for event in triggers)


def test_conversation_only_engine_ignores_standing():
    e = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1, enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    standing = lambda t: ([Obs("T1", None, None, True)], {}, set())
    assert run(e, [(T(11), T(11) + timedelta(seconds=180), standing)]) == []
    talking = lambda t: ([
        Obs("T1", None, None, True, interaction=INTERACTION, participants=("T1", "T2")),
        Obs("T2", None, None, True, interaction=INTERACTION, participants=("T1", "T2")),
    ], {}, set())
    triggered = [event for event in run(e, [(T(11), T(11) + timedelta(seconds=602), talking)])
                 if event.phase == "trigger"]
    assert len(triggered) == 2 and {event.kind for event in triggered} == {INTERACTION}


def test_standing_focus_engine_detects_alone_and_conversation_without_overlap():
    e = RuleEngine(
        RuleConfig(), WorkSchedule(), sample_s=1,
        enabled_kinds=(STANDING, INTERACTION, GROUP_DISCUSSION),
    )
    alone = lambda t: ([Obs("T1", None, None, True)], {}, set())
    alone_triggers = [event for event in run(e, [(T(11), T(11) + timedelta(seconds=602), alone)])
                      if event.phase == "trigger"]
    assert len(alone_triggers) == 1 and alone_triggers[0].kind == STANDING

    talking = lambda t: ([
        Obs("T1", None, None, True, interaction=INTERACTION, participants=("T1", "T2")),
        Obs("T2", None, None, True, interaction=INTERACTION, participants=("T1", "T2")),
    ], {}, set())
    talk_events = run(
        RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                   enabled_kinds=(STANDING, INTERACTION, GROUP_DISCUSSION)),
        [(T(12), T(12) + timedelta(seconds=602), talking)],
    )
    talk_triggers = [event for event in talk_events if event.phase == "trigger"]
    assert {event.kind for event in talk_triggers} == {INTERACTION}
    assert STANDING not in {event.kind for event in talk_triggers}


def test_conversation_engine_rejects_seated_only_and_moving_participants():
    # Sitting↔sitting must never trigger, even if the vision layer mis-labels them.
    engine = RuleEngine(
        RuleConfig(), WorkSchedule(), sample_s=1,
        enabled_kinds=(INTERACTION, GROUP_DISCUSSION),
    )
    keys = ("T1", "T2")

    def both_seated(t):
        obs = [
            Obs(key, None, None, False, moving=False,
                interaction=INTERACTION, participants=keys)
            for key in keys
        ]
        return obs, {}, set()

    events = run(engine, [(T(11), T(11) + timedelta(seconds=603), both_seated)])
    assert not [event for event in events if event.phase == "trigger"]

    def both_moving(t):
        obs = [
            Obs(key, None, None, True, moving=True,
                interaction=INTERACTION, participants=keys)
            for key in keys
        ]
        return obs, {}, set()

    events = run(engine, [(T(11), T(11) + timedelta(seconds=603), both_moving)])
    assert not [event for event in events if event.phase == "trigger"]


def test_standing_with_sitting_interaction_triggers_both_after_more_than_600s():
    engine = RuleEngine(
        RuleConfig(), WorkSchedule(), sample_s=1,
        enabled_kinds=(INTERACTION, GROUP_DISCUSSION),
    )
    keys = ("T1", "T2")

    def mixed(t):
        return [
            Obs("T1", None, None, True, interaction=INTERACTION, participants=keys),
            Obs("T2", None, None, False, interaction=INTERACTION, participants=keys),
        ], {}, set()

    # Exactly 600s must not trigger.
    assert not [
        e for e in run(engine, [(T(11), T(11) + timedelta(seconds=600), mixed)])
        if e.phase == "trigger"
    ]

    engine = RuleEngine(
        RuleConfig(), WorkSchedule(), sample_s=1,
        enabled_kinds=(INTERACTION, GROUP_DISCUSSION),
    )
    events = run(engine, [(T(11), T(11) + timedelta(seconds=602), mixed)])
    triggers = [e for e in events if e.phase == "trigger"]
    assert {e.subject.key for e in triggers} == {"T1", "T2"}
    assert all(e.kind == INTERACTION and e.info.duration_s > 600 for e in triggers)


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
    for i in range(22):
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
    for i in range(22, 26):
        later += e2.step(T(10) + timedelta(seconds=30 * i),
                         [Obs("E9", "E9", "DIALER", True, interaction=INTERACTION, participants=("E9", "T8"))])
    assert [x.phase for x in later if x.kind == INTERACTION] == []
    assert e2.subjects["E9"].eps[INTERACTION].triggered is True
    assert e2.subjects["E9"].eps[INTERACTION].start == T(10)


def _talk(keys, kind=None, standing=True):
    kind = kind or (GROUP_DISCUSSION if len(keys) >= 3 else INTERACTION)
    return [Obs(key, None, None, standing, interaction=kind, participants=tuple(keys)) for key in keys]


def test_member_joining_does_not_restart_the_conversation_timer():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    # 300 s one-to-one, then a third person joins for 306 s: 606 s continuous standing talk.
    for second in range(300):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2")))
    for second in range(300, 606):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2", "T3")))
    triggers = [e for e in events if e.phase == "trigger"]
    by_key = {e.subject.key: e for e in triggers}
    assert set(by_key) == {"T1", "T2"}          # T3 has only 306 s of its own talk
    assert all(e.kind == GROUP_DISCUSSION for e in triggers)
    assert all(e.info.start == T(11) for e in triggers)
    assert all(e.info.duration_s > 600 for e in triggers)
    assert set(by_key["T1"].info.members) == {"T1", "T2", "T3"}


def test_member_leaving_keeps_the_remaining_pair_timer_and_reports_group():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    for second in range(250):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2", "T3")))
    for second in range(250, 610):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2")))
    events += engine.close_all()
    triggers = [e for e in events if e.phase == "trigger"]
    assert {e.subject.key for e in triggers} == {"T1", "T2"}
    assert all(e.kind == GROUP_DISCUSSION and e.info.start == T(11) for e in triggers)
    closes = [e for e in events if e.phase == "close" and e.subject.key in ("T1", "T2")]
    assert closes and all(e.kind == GROUP_DISCUSSION for e in closes)


def test_one_to_one_upgrades_to_group_on_close_when_someone_joins_after_trigger():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    for second in range(605):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2")))
    for second in range(605, 640):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2", "T3")))
    events += engine.close_all()
    t1 = [e for e in events if e.subject.key == "T1"]
    assert [(e.phase, e.kind) for e in t1] == [("trigger", INTERACTION), ("close", GROUP_DISCUSSION)]


def test_passer_by_pausing_beside_a_conversation_is_not_a_participant():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    pause_s = int(CONVERSATION_MEMBER_MIN_S) - 5
    for second in range(300):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2")))
    # A walker stops next to the pair for less than the participant dwell, then walks on.
    for second in range(300, 300 + pause_s):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2", "T9")))
    for second in range(300 + pause_s, 610):
        events += engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2")))
    events += engine.close_all()
    pair = [e for e in events if e.subject.key in ("T1", "T2")]
    assert {(e.phase, e.kind) for e in pair} == {("trigger", INTERACTION), ("close", INTERACTION)}
    assert all(set(e.info.members) == {"T1", "T2"} for e in pair)
    assert not [e for e in events if e.subject.key == "T9"]


def test_seated_talk_never_triggers_even_for_thirty_minutes():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=5,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    for step in range(0, 30 * 60, 5):
        events += engine.step(T(11) + timedelta(seconds=step),
                              _talk(("T1", "T2", "T3"), standing=False))
    assert events == []


def test_conversation_members_survive_checkpoint_and_rekey_without_double_count():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    for second in range(301):
        engine.step(T(11) + timedelta(seconds=second), _talk(("T1", "T2")))
    restored = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                          enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    restored.load_dict(engine.to_dict())
    restored.rekey("T2", "E7", "E7", "DIALER")
    assert restored.subjects["T1"].conv_members == {"T1", "E7"}
    assert set(restored.subjects["T1"].conv_seen) == {"T1", "E7"}
    triggers = []
    for second in range(301, 603):
        obs = [Obs("T1", None, None, True, interaction=INTERACTION, participants=("E7", "T1")),
               Obs("E7", "E7", "DIALER", True, interaction=INTERACTION, participants=("E7", "T1"))]
        triggers += [e for e in restored.step(T(11) + timedelta(seconds=second), obs) if e.phase == "trigger"]
    assert {e.subject.key for e in triggers} == {"T1", "E7"}
    assert all(e.kind == INTERACTION and e.info.start == T(11) for e in triggers)
    assert all(len(e.info.members) == 2 for e in triggers)


def test_lunch_period_produces_no_behaviour_events():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION, STANDING))
    events = []
    for second in range(0, 30 * 60, 5):
        events += engine.step(T(13, 30) + timedelta(seconds=second), _talk(("T1", "T2")))
    assert events == []
    assert not any(s.eps[INTERACTION].active for s in engine.subjects.values())


def test_activity_spanning_lunch_excludes_lunch_from_duration_without_duplicating():
    """5 min before lunch + ~5 min after → one trigger; lunch not counted; no duplicate."""
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    # 13:25–13:30 talking (300 s eligible, under the 600 s gate)
    for second in range(0, 5 * 60, 1):
        events += engine.step(T(13, 25) + timedelta(seconds=second), _talk(("T1", "T2")))
    # Lunch samples: pause only — no detections.
    for second in range(0, 30 * 60, 5):
        events += engine.step(T(13, 30) + timedelta(seconds=second), _talk(("T1", "T2")))
    assert not [e for e in events if e.phase == "trigger"]
    # Resume after lunch (seek-style gap from last lunch sample is fine; engine pauses).
    for second in range(0, 5 * 60 + 5, 1):
        events += engine.step(T(14, 0) + timedelta(seconds=second), _talk(("T1", "T2")))
    triggers = [e for e in events if e.phase == "trigger" and e.kind == INTERACTION]
    assert len(triggers) == 2  # one per participant subject
    assert all(e.info.start == T(13, 25) for e in triggers)
    # Eligible ≈ 300 s morning + 301–305 s afternoon; wall clock would be ~2100 s with lunch.
    assert all(e.info.duration_s > 600 for e in triggers)
    assert all(e.info.duration_s < 700 for e in triggers)
    assert all(e.info.duration_s < (e.info.end - e.info.start).total_seconds() - 1700
               for e in triggers)


def test_unverified_timeline_does_not_apply_lunch_exclusion():
    engine = RuleEngine(RuleConfig(), WorkSchedule(), sample_s=1, enforce_schedule=False,
                        enabled_kinds=(INTERACTION, GROUP_DISCUSSION))
    events = []
    for second in range(0, 602, 1):
        events += engine.step(T(13, 30) + timedelta(seconds=second), _talk(("T1", "T2")))
    triggers = [e for e in events if e.phase == "trigger"]
    assert triggers and all(e.info.duration_s > 600 for e in triggers)
