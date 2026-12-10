"""remove_objects ("빨간 큐브, 초록 물병, 노랑 테이프 빼고 다 지워"): the function, its simulator command and the answers."""
from voice import tools
from voice.sim_link import SimEditor

OBJS = {'state': 'ready', 'scan': 3, 'unknown_obstacles': 8,
        'objects': [{'id': 'g0', 'label': 'green bottle'}, {'id': 'g1', 'label': 'yellow tape'},
                    {'id': 'g2', 'label': 'red cube'}, {'id': 'g3', 'label': 'grey bowl'}]}


def _editor(reply=None):
    ed = SimEditor.__new__(SimEditor)                     # no simulator: _command is replaced
    ed.status, ed._objects_scan, ed.sent = {'objects': OBJS}, None, []

    def command(name, **fields):
        ed.sent.append((name, fields))
        return reply(name, fields) if reply else {'accepted': True, 'detail': {}}
    ed._command = command
    return ed


def test_declared_with_keep_remove_and_unknown():
    decl = {d['name']: d for d in tools.DECLARATIONS}['remove_objects']
    assert set(decl['parameters']['properties']) == {'keep_object_ids', 'remove_object_ids', 'remove_unknown'}
    assert '남기고 다 지워' in decl['description'] and '다시 나타난다' in decl['description']
    assert 'remove_objects' in tools.NAMES


def test_without_a_list_in_this_conversation_it_returns_the_list_and_sends_nothing():
    ed = _editor()
    res = ed.handle('remove_objects', {'keep_object_ids': ['red cube', 'green bottle']})
    assert res['status'] == 'failed' and res['reason'] == 'objects_unknown' and ed.sent == []
    assert [o['id'] for o in res['objects']] == ['g0', 'g1', 'g2', 'g3'] and res['unknown_obstacles'] == 8
    assert ed._objects_scan == 3                          # the next call is bound to that scan


def test_keep_is_sent_with_the_scan_and_reports_what_was_removed():
    detail = {'removed_now': [{'id': 'g3', 'label': 'grey bowl'}], 'removed_unknown_now': 8,
              'objects': OBJS['objects'][:3], 'unknown_obstacles': 0}
    ed = _editor(lambda n, f: {'accepted': True, 'detail': detail})
    ed._objects_scan = 3
    res = ed.handle('remove_objects', {'keep_object_ids': ['g2', 'g0', 'g1'], 'remove_object_ids': []})
    assert ed.sent == [('remove_objects', {'remove_unknown': False, 'scan': 3, 'keep_ids': ['g2', 'g0', 'g1']})]
    assert res == {'status': 'applied', 'removed': [{'id': 'g3', 'label': 'grey bowl'}], 'removed_unknown': 8,
                   'objects': OBJS['objects'][:3], 'unknown_obstacles': 0}


def test_unknown_only_and_bad_arguments():
    ed = _editor()
    ed._objects_scan = 3
    ed.handle('remove_objects', {'remove_unknown': True})
    assert ed.sent[-1] == ('remove_objects', {'remove_unknown': True, 'scan': 3})
    for bad in ({}, {'keep_object_ids': []}, {'keep_object_ids': ['g0'], 'remove_object_ids': ['g1']},
                {'remove_object_ids': 'g0'}, {'remove_unknown': 'yes'}):
        assert ed.handle('remove_objects', bad) == {'status': 'error', 'reason': 'bad_objects'}, bad
    assert len(ed.sent) == 1


def test_stale_ids_give_the_new_list_back():
    now = dict(OBJS, scan=4)
    ed = _editor(lambda n, f: {'accepted': False, 'reason_code': 'STALE_OBJECTS', 'status': {'objects': now}})
    ed._objects_scan = 3
    res = ed.handle('remove_objects', {'remove_object_ids': ['g3']})
    assert res['reason'] == 'stale_objects' and len(res['objects']) == 4 and ed._objects_scan == 4


def test_find_objects_remembers_the_scan():
    ed = _editor(lambda n, f: {'accepted': True})
    ed._wait_status = lambda key, done, t: {'objects': OBJS}
    res = ed.handle('find_objects', {})
    assert res['status'] == 'applied' and ed._objects_scan == 3
