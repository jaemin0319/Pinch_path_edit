"""go_home ("홈으로 가"): 어느 상태에서든 return_home을 보낸다 (2026-12-07 "홈자세로 돌아가는건 조건없이 언제든")."""
from voice import tools
from voice.sim_link import (AT_HOME, ASK_HOME, HOME_DONE, HOME_NEXT_OBJECT, NO_PATHS, PATHS_CLEARED,
                            QUESTION_FUNCTIONS, SimEditor, _announcement)


def _editor(detail='', accepted=True, code=''):
    ed = SimEditor.__new__(SimEditor)                     # no simulator: _command is replaced
    ed.status, ed.sent, ed._stop_seq = {'state': 'GENERATED'}, [], 0
    ed.ladder = type('Ladder', (), {'forget': lambda self: None})()

    def command(name, **fields):
        ed.sent.append((name, fields))
        return {'accepted': accepted, 'detail': detail, 'reason_code': code, 'status': {'state': 'HOLD'}}
    ed._command = command
    return ed


def test_declared_and_sent_without_a_revision():
    assert 'go_home' in tools.NAMES
    ed = _editor()
    assert ed.handle('go_home', {}) == {'status': 'validating', 'next': 'auto_run_if_passed'}
    assert ed.sent == [('return_home', {})]
    assert _editor('AT_HOME').handle('go_home', {}) == {'status': 'applied', 'say': AT_HOME}
    assert _editor('STOPPING').handle('go_home', {})['status'] == 'stopping'
    assert _editor(accepted=False, code='ARM_NOT_ARMED').handle('go_home', {})['reason'] == 'arm_not_armed'


def test_what_is_said_at_home():
    def done(**status):
        return _announcement({'kind': 'execution_end', 'state': 'DONE', 'actor': 'voice', 'data': {},
                              'status': dict(status, last_exec={'phase': 'return', 'kind': 'return_home'})})
    assert done() == ASK_HOME                                          # the demo: a new target?
    assert done(objects={'state': 'ready'}) == HOME_NEXT_OBJECT         # camera objects: which object next?
    assert QUESTION_FUNCTIONS[HOME_NEXT_OBJECT] == frozenset({'go_via_objects', 'find_objects'})
    assert done(stations={'labels': {}}) == HOME_DONE


def test_clear_paths_is_sent_without_a_revision():
    """"경로 다 지워줘": clear_paths, 상태도 판번호도 보지 않는다. 처음으로·초기화는 그대로 수정만 되돌린다(reset_edit)."""
    assert 'clear_paths' in tools.NAMES
    decl = {d['name']: d['description'] for d in tools.DECLARATIONS}
    assert '경로 다 지워줘' in decl['clear_paths'] and '"처음으로"' in decl['reset_edit']
    ed = _editor()
    assert ed.handle('clear_paths', {}) == {'status': 'applied', 'say': PATHS_CLEARED}
    assert ed.sent == [('clear_paths', {})]
    assert _editor('NOTHING').handle('clear_paths', {}) == {'status': 'applied', 'say': NO_PATHS}
    assert _editor('STOPPING').handle('clear_paths', {})['status'] == 'stopping'
