"""Gemini Live 실시간 세션 연결: ChatKHU(BAZE 게이트웨이) 경유 또는 Google 직접.

VOICE_BACKEND (~/.config/pinch_khu/env 또는 환경변수)로 고른다.
- chatkhu (기본): BAZE_API_KEY.
  1) POST /realtime/sessions/ 로 1회용 토큰(60초)을 받고
  2) wss://.../{url}?token= 에 WebSocket으로 붙는다.
  세션 요청과 WebSocket 모두 User-Agent를 curl/8.5.0으로 보내야 403을 피한다.
  토큰은 한 번만 쓸 수 있으므로 연결할 때마다 새로 받는다.
- gemini: GEMINI_API_KEY로 Google Live API(BidiGenerateContent)에 바로 붙는다. 메시지 형식은 ChatKHU 경유와 같다
  (ChatKHU가 그대로 중계한다). 2026-12-07 ChatKHU 키가 폐기되어 추가했다. 키는 헤더로만 보내고 출력하지 않는다.
"""

import json
import os
import urllib.error
import urllib.request

import websockets

from voice import console

BASE = 'https://factchat-cloud.mindlogic.ai'
SESSIONS_PATH = '/v1/gateway/realtime/sessions/'
USER_AGENT = 'curl/8.5.0'
GEMINI_LIVE_URL = ('wss://generativelanguage.googleapis.com/ws/'
                   'google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent')
BACKENDS = {'chatkhu': ('ChatKHU', 'BAZE_API_KEY'), 'gemini': ('Gemini', 'GEMINI_API_KEY')}


class GatewayError(RuntimeError):
    pass


def backend() -> str:
    b = os.environ.get('VOICE_BACKEND', '').strip().lower() or 'chatkhu'
    if b not in BACKENDS:
        raise GatewayError(f'VOICE_BACKEND={b}: chatkhu 또는 gemini만 됩니다.')
    return b


def name() -> str:
    """사용자에게 보이는 연결 이름 (ChatKHU / Gemini)."""
    return BACKENDS[backend()][0]


def api_key() -> str:
    var = BACKENDS[backend()][1]
    key = os.environ.get(var, '').strip()
    if not key:
        raise GatewayError(f'환경변수 {var}가 비어 있습니다.')
    console.register_secret(key)
    return key


def new_session(model: str) -> dict:
    """{"token", "url"}을 돌려준다(Google 직접이면 빈 dict). 동기 함수이므로 asyncio.to_thread로 부른다."""
    if backend() == 'gemini':
        api_key()
        return {}
    req = urllib.request.Request(
        BASE + SESSIONS_PATH,
        data=json.dumps({'model': model}).encode(),
        headers={'Authorization': 'Bearer ' + api_key(),
                 'Content-Type': 'application/json', 'User-Agent': USER_AGENT},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            session = json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors='replace')[:300]
        raise GatewayError(console.redact(f'세션 발급 실패 HTTP {exc.code}: {body}')) from None
    except (urllib.error.URLError, TimeoutError) as exc:
        raise GatewayError(console.redact(f'세션 발급 실패: {exc}')) from None
    if not session.get('token') or not session.get('url'):
        raise GatewayError(f'세션 응답에 token/url이 없습니다: {list(session)}')
    return session


async def open_socket(session: dict):
    if backend() == 'gemini':
        return await websockets.connect(GEMINI_LIVE_URL, max_size=None,
                                        additional_headers={'x-goog-api-key': api_key()})
    url = BASE.replace('https', 'wss', 1) + session['url'] + '?token=' + session['token']
    return await websockets.connect(url, max_size=None, user_agent_header=USER_AGENT)
