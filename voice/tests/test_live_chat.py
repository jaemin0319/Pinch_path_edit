"""2026-11-23 사용자: "사용자가 말 끝나면 채팅방에 바로, 말할 때도 실시간으로" / Gemini가 이름을 못 붙인 스캔은 그렇다고 말한다."""
import asyncio

from voice.session import LiveAssistant
from voice.sim_link import SimEditor
from voice.turn_log import Turn


class _Chat:
    fail_mode = False

    def __init__(self):
        self.sent = []

    def chat(self, role, text, key=None, partial=False):
        self.sent.append((role, text, key, partial))


class _Gate:
    open = True

    def close_question(self):
        pass

    def question_spoken(self):
        pass


def _assistant():
    a = LiveAssistant.__new__(LiveAssistant)            # no ChatKHU connection
    a._editor, a._mic, a._handle = _Chat(), None, None
    a._logger = type('L', (), {'write': lambda self, turn, fail_mode: None})()
    a._gate, a._turn_done, a._tool_tasks, a._speaker = _Gate(), asyncio.Event(), set(), None
    a._observe = lambda text: None
    a._turn_seq = 0
    a._reset_turn()
    return a


def _heard(text):
    return {'serverContent': {'inputTranscription': {'text': text}}}


def test_the_user_bubble_grows_while_speaking_and_is_final_when_the_ai_answers():
    a = _assistant()
    run = lambda m: asyncio.run(a._on_message(None, m))                     # noqa: E731
    run(_heard('테이프에서 '))
    run(_heard('빨간 큐브로 가 줘'))
    assert a._editor.sent == [('user', '테이프에서', 'u1', True), ('user', '테이프에서 빨간 큐브로 가 줘', 'u1', True)]
    run({'serverContent': {'outputTranscription': {'text': '경로를 '}}})         # the AI starts: the user is done
    run({'serverContent': {'outputTranscription': {'text': '만들었어요.'}}})
    assert a._editor.sent[2:] == [('user', '테이프에서 빨간 큐브로 가 줘', 'u1', False)]
    run({'serverContent': {'turnComplete': True}})
    assert a._editor.sent[3:] == [('kuong', '경로를 만들었어요.', None, False)]   # no second user bubble
    run(_heard('이대로 가자'))                                                  # next turn: a new bubble
    assert a._editor.sent[-1] == ('user', '이대로 가자', 'u2', True)


def test_a_function_call_also_ends_the_users_words():
    a = _assistant()
    a._turn = Turn(user='물체 찾아 줘')
    a._user_bubble(final=False)
    a._on_tool_call = lambda ws, call: asyncio.sleep(0)
    asyncio.run(a._on_message(None, {'toolCall': {'functionCalls': []}}))
    assert a._editor.sent[-1] == ('user', '물체 찾아 줘', 'u1', False)


def test_announcements_make_no_user_bubble():
    a = _assistant()
    a._turn = Turn(user='[알림] 검증을 통과했어요.')
    a._turn.ai = '검증을 통과했어요.'
    a._finish_turn()
    assert a._editor.sent == [('kuong', '검증을 통과했어요.', None, False)]


def test_a_scan_without_names_is_not_an_empty_desk():
    ed = SimEditor.__new__(SimEditor)
    ed._objects_scan = None
    ed._command = lambda name, **f: {'accepted': True}
    ed._wait_status = lambda key, done, t: {'objects': {
        'state': 'ready', 'scan': 4, 'objects': [], 'unknown_obstacles': 6,
        'error': 'Gemini request failed: The read operation timed out'}}
    res = ed.handle('find_objects', {})
    assert res['status'] == 'applied' and res['names_failed'] and res['names_error'] == 'no_answer'
    assert res['unknown_obstacles'] == 6


# ---------------------------------------------------------------- 말과 글을 함께 (2026-12-07 사용자: "채팅모드랑 음성모드랑
# 굳이 구분하지마. 늘 둘다 가능하게 … 시뮬상에서 채팅을 쳐도 대화 가능하게")
class _Ws:
    def __init__(self, a):
        self.a, self.sent = a, []

    async def send(self, raw):
        import json
        self.sent.append(json.loads(raw))
        self.a._turn_done.set()                     # the AI answered at once


def _typing(items, mic):
    from voice.session import ChatText  # noqa: F401
    a = _assistant()
    opened = []
    a._gate.open_now = lambda: opened.append(True)
    a._mic, a._echo_input, a._lines = mic, False, asyncio.Queue()
    for it in items:
        a._lines.put_nowait(it)
    ws = _Ws(a)

    async def go():
        await asyncio.wait_for(a._text_loop(ws), 2)
    asyncio.run(go())
    texts = [m['clientContent']['turns'][0]['parts'][0]['text'] for m in ws.sent]
    return a, texts, opened


def test_a_line_typed_in_the_simulator_chat_is_the_users_next_turn_while_the_mic_is_on():
    from voice.session import ChatText
    a, texts, opened = _typing([ChatText('물체 찾아 줘'), None, ChatText('q'), 'q'], mic=object())
    # the terminal's input ending (None) does not end the talk while the mic is on; "q" typed in the chat is words
    assert texts == ['물체 찾아 줘', 'q']
    assert ('user', '물체 찾아 줘', 'u1', False) in a._editor.sent and opened     # a bubble, no wake word needed


def test_without_a_mic_the_terminal_ending_still_ends_the_talk():
    a, texts, _ = _typing(['안녕', None, '들리지 않는 줄'], mic=None)
    assert texts == ['안녕']


def test_the_simulator_link_hands_a_typed_line_over():
    import queue
    import threading
    ed = SimEditor.__new__(SimEditor)
    msgs = [{'v': 1, 'type': 'mic_mute', 'on': True}, {'v': 1, 'type': 'user_text', 'text': '  국그릇으로   가자 '}]

    class _Conn:
        def recv_bytes(self, n):
            import json
            if not msgs:
                raise EOFError
            return json.dumps(msgs.pop(0), ensure_ascii=False).encode()
    ed._conn, ed.refused, ed.connected = _Conn(), '', True
    ed._hello, ed._cv, ed.announcements, ed._results = threading.Event(), threading.Condition(), queue.Queue(), {}
    got = []
    ed.on_text = got.append
    ed.mic_muted = False
    ed._reader()
    assert got == ['국그릇으로 가자'] and ed.mic_muted is True


def test_muted_the_mic_sends_silence_and_typing_still_works():
    """2026-12-07 사용자: "음소거 돼있으면 음성 입력은 안받는거야": 마이크 소리 대신 무음을 보낸다."""
    import base64
    import json
    from types import SimpleNamespace as NS
    a = _assistant()
    a._cfg = NS(mute_mic_while_speaking=True, listen_while_moving=False)
    a._editor.mic_muted = False
    loud = b'\x10\x20' * 160
    states = [False, True, True, False]

    class _Mic:
        async def read_chunk(self):
            if not states:
                raise EOFError
            a._editor.mic_muted = states.pop(0)       # the button pressed between chunks
            return NS(pcm16=loud)
    a._mic = _Mic()
    sent = []

    class _W:
        async def send(self, raw):
            sent.append(base64.b64decode(json.loads(raw)['realtimeInput']['audio']['data']))
    try:
        asyncio.run(a._mic_loop(_W()))
    except EOFError:
        pass
    assert sent == [loud, bytes(len(loud)), bytes(len(loud)), loud]
