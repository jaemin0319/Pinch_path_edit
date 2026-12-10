"""AI에게 주는 함수 선언과 가짜 처리기.

아직 경로를 실제로 고치지 않는다. 함수 이름과 인자를 받아 가짜 결과를 돌려준다.
fail 모드가 켜져 있으면 수정 함수(move_here, move_region)는 실패를 돌려준다.
"""

from typing import Any

DIRECTIONS = ['up', 'down', 'left', 'right', 'toward_me', 'away']
AMOUNTS = ['small', 'medium', 'large']
REGIONS = ['start', 'middle', 'end', 'whole']

_DIRECTION = {
    'type': 'STRING', 'enum': DIRECTIONS,
    'description': '사용자 몸 기준. up 위, down 아래, left 왼쪽(A 쪽), right 오른쪽(B 쪽), '
                   'toward_me 앞쪽("앞으로", "내 쪽"), away 뒤쪽("뒤로", "저쪽"). 말할 때는 앞쪽·뒤쪽이라고 한다',
}
_AMOUNT = {
    'type': 'STRING', 'enum': AMOUNTS,
    'description': 'small 조금, medium 보통, large 많이. 말하지 않았으면 small',
}
_DISTANCE = {
    'type': 'NUMBER',
    'description': '사용자가 "5센티", "2cm"처럼 숫자로 거리를 말했을 때만 넣는다(cm). 넣으면 amount 대신 이 값을 쓴다.',
}
MAX_DISTANCE_CM = 15.0

DECLARATIONS = [
    {'name': 'start_edit',
     'description': '시뮬레이터의 경로 수정 모드를 켠다. 켜져야 손가락(가리키기·집기)으로 경로를 고칠 수 있다. '
                    '예: "경로 수정할래", "경로 고칠래", "수정 모드", "고칠게", "수정할래"'},
    {
        'name': 'move_here',
        'description': '사용자가 손가락으로 가리킨 곳("여기", "이쪽", "이 부분")의 경로를 옮긴다.',
        'parameters': {'type': 'OBJECT', 'properties': {
            'direction': _DIRECTION, 'amount': _AMOUNT, 'distance_cm': _DISTANCE,
        }, 'required': ['direction', 'amount']},
    },
    {
        'name': 'move_region',
        'description': '경로의 구간을 옮긴다. start 시작 부분, middle 가운데, end 끝 부분, whole 전체.',
        'parameters': {'type': 'OBJECT', 'properties': {
            'region': {'type': 'STRING', 'enum': REGIONS},
            'direction': _DIRECTION, 'amount': _AMOUNT, 'distance_cm': _DISTANCE,
        }, 'required': ['region', 'direction', 'amount']},
    },
    {
        'name': 'adjust_amount',
        'description': '직전에 옮긴 양이 모자라거나 지나치다고 할 때 부른다. 직전 수정을 취소하고, 같은 곳·같은 방향으로 '
                       '한 단계 큰(more) 또는 작은(less) 양으로 다시 옮긴다. 단계는 조금 → 보통 → 많이. '
                       'more 예: "조금만 더", "좀 더", "아직 모자라", "부족해", "더 가". '
                       'less 예: "너무 갔어", "너무 많이 갔어", "좀 줄여", "살짝만 덜", "과해", "지나쳤어", "아까보다 조금만".',
        'parameters': {'type': 'OBJECT', 'properties': {
            'change': {'type': 'STRING', 'enum': ['more', 'less']},
        }, 'required': ['change']},
    },
    {'name': 'stop_motion',
     'description': '로봇 이동(또는 검증)을 즉시 멈춘다. 예: "멈춰", "정지", "스톱", "그만", "잠깐 멈춰"'},
    {'name': 'continue_motion',
     'description': '멈춘 뒤, 멈춘 자리에서 원래 가던 쪽으로 마저 간다. 예: "계속 가", "다시 가", "마저 가", "가던 대로 가"'},
    {'name': 'go_back',
     'description': '멈춘 뒤 또는 목표에 도착한 뒤, 가던 길을 거꾸로 따라 돌아간다(홈 자세로 바로 가는 것은 go_home). '
                    '예: "돌아가", "돌아와", "반대로 가", "그냥 돌아가", "가던 길 반대로"'},
    {'name': 'go_home',
     'description': '언제든 로봇을 홈 자세(처음 자세)로 돌려보낸다. 지금 무엇을 하고 있든(움직이는 중이면 먼저 멈추고, 수정·검증·'
                    '경로 계획 중이면 그만두고) 다른 곳을 들르지 않고 지금 자리에서 홈까지 곧장 직선으로 가는 경로를 만들어 '
                    '검증하고, 통과하면 바로 움직인다(직선이 안 되면 위로 올라갔다가 간다). '
                    '예: "홈으로 가", "홈으로", "홈포즈로 돌아가자", "홈 자세로 돌아가", "홈 포지션", "처음 자세로 가", '
                    '"원래 자세로 돌아가"'},
    {'name': 'edit_return_path',
     'description': '목표에 도착한 뒤, 돌아오는 길을 고치기 시작한다. 예: "돌아오는 길 수정할래", "돌아오는 길 고칠래"'},
    {'name': 'new_target',
     'description': '처음 자리로 돌아온 뒤, 새 목표와 새 가는 길을 만든다. 예: "새 목표", "다시 해 보자"'},
    {'name': 'set_target_from_camera',
     'description': '카메라가 책상 위에서 찾은 물체를 목표로 정하고 새 가는 길을 만든다. 물체가 여러 개면 사용자가 검지로 '
                    '가리킨 물체. 예: "이 물체로 목표 바꿔 줘", "저 컵을 목표로 해", "카메라로 목표 잡아 줘"'},
    {'name': 'go_to_station',
     'description': '시연: 로봇이 설거지 바구니(S)에 있을 때 다음에 갈 곳을 고른다. 바구니에서 그곳까지 직선 경로를 '
                    '그리고 수정 모드를 켠다. B = 국그릇 = 7번 ("B", "비", "B로 가자", "B지점", "국그릇", "국그릇으로 가자", "국", "칠번"), '
                    'C = 밥그릇 = 8번 ("C", "씨", "시", "C로 가자", "C지점", "밥그릇", "밥그릇으로 가자", "밥", "팔번"). '
                    '앱이 "남은 ~로 갈까요?"라고 물었을 때 그렇다는 답("응", "가자")이면 그 남은 곳으로 부른다.',
     'parameters': {'type': 'OBJECT', 'properties': {
         'station': {'type': 'STRING', 'enum': ['B', 'C']},
     }, 'required': ['station']}},
    {'name': 'save_paths',
     'description': '지금까지 움직인 가는 길과 돌아오는 길을 파일로 저장한다. 예: "경로 저장해", "저장해 줘". '
                    '처음 자리로 돌아온 뒤 "새 목표로 다시 해 볼까요?"에 아니라고 답했을 때도 부른다.'},
    {'name': 'undo_edit', 'description': '바로 직전 수정 하나를 되돌린다. 예: "되돌려", "방금 거 취소"'},
    {'name': 'reset_edit', 'description': '지금 경로에 한 수정만 모두 버리고 처음 만든 경로로 돌아간다(경로는 남는다). '
                                          '예: "처음으로", "초기화", "수정한 거 다 취소"'},
    {'name': 'clear_paths',
     'description': '경로를 모두 지우고 시뮬레이터를 처음 켰을 때처럼 아무 경로도 목표도 없는 화면으로 돌린다(지금 경로와 '
                    '수정, 가는 길·돌아오는 길, 물체 경로, 검증 모두). 로봇팔은 그 자리에 있고 움직이지 않는다(홈으로 가려면 '
                    'go_home). 움직이는 중이면 먼저 멈춘다. 카메라 물체 목록은 그대로 둔다(물체 지우기는 remove_objects). '
                    '예: "경로 다 지워줘", "경로 다 지우고 처음으로", "경로 전부 지워", "경로 없애 줘", "경로 삭제해"'},
    {'name': 'finish_edit',
     'description': '수정을 마친다. 바로 움직이지 않고 앱이 "검증 후 이동할까요?"라고 묻는다. '
                    '예: "수정 완료", "이 경로로 할게", "이걸로 할게", "다 됐어", "이제 끝"'},
    {'name': 'validate_and_move',
     'description': '앱이 "검증 후 이동할까요?"라고 물었을 때 그렇다고 답하면 부른다. 지금 경로를 검증하고, 통과하면 '
                    '바로 그 경로로 움직인다. 실패하면 실패한 곳을 보여 주고 수정 모드로 돌아간다. '
                    '예(그 질문의 답): "어", "응", "네", "그래", "좋아", "해 줘", "가자"'},
    {'name': 'find_objects',
     'description': '카메라로 책상 위 물체를 다시 찾는다(실시간 인식이라 바로 끝난다). '
                    '결과 objects의 id, 영어 이름(label), '
                    '높이(height_cm)로 사용자가 말한 물체를 고른다. 예: "물체 찾아 줘", "뭐가 있는지 봐 줘", "다시 찾아 봐", '
                    '"물체 옮겼어"'},
    {'name': 'go_via_objects',
     'description': '물체를 찍고(그 물체 2cm 위까지 갔다가) 다음 물체로 가는 경로를 만든다. 다른 물체는 팔 전체가 피하고, '
                    '경로는 자동으로 검증된다. 경로만 만들고 움직이지 않는다(손과 말로 고칠 수 있다). '
                    '예: "음료수통 찍고 빨간 큐브로 가줘" → object_ids [음료수통 id, 빨간 큐브 id], "테이프로 가줘" → [테이프 id]',
     'parameters': {'type': 'OBJECT', 'properties': {
         'object_ids': {'type': 'ARRAY', 'items': {'type': 'STRING'},
                        'description': '들를 순서대로 find_objects 결과의 id (예: ["g1", "g3"]). 마지막이 도착지'},
     }, 'required': ['object_ids']}},
    {'name': 'remove_objects',
     'description': '카메라가 찾은 물체(세그멘테이션)를 지금 물체 목록에서 지운다. 지운 물체는 화면에 그리지 않고, 그 뒤에 '
                    '만드는 경로가 피하지도 않는다. 이미 만든 경로는 그대로다(새로 피하게 하려면 경로를 다시 만든다). '
                    '다음에 find_objects로 다시 찾으면 모든 물체가 다시 나타난다. 로봇은 움직이지 않는다. '
                    'keep_object_ids: "A, B, C만 남기고 다 지워", "A, B 빼고 다 지워", "A만 남겨" → 남길 물체의 id '
                    '(나머지 물체와 이름 없는 물체는 모두 지운다). remove_object_ids: "A 지워", "A랑 B는 빼" → 지울 물체의 id. '
                    'remove_unknown: "이름 없는 물체 지워", "회색 상자 지워", "하얀색으로 표시된 거 다 지워" → true '
                    '(이름 없이 깊이로만 잡힌 장애물 전부). keep_object_ids와 remove_object_ids는 함께 쓰지 않는다. '
                    'id는 find_objects 또는 이 함수 결과의 objects에서만 고른다',
     'parameters': {'type': 'OBJECT', 'properties': {
         'keep_object_ids': {'type': 'ARRAY', 'items': {'type': 'STRING'},
                             'description': '남길 물체 id (예: ["g0", "g1", "g2"]). 이것 말고는 모두 지운다'},
         'remove_object_ids': {'type': 'ARRAY', 'items': {'type': 'STRING'},
                               'description': '지울 물체 id (예: ["g3"])'},
         'remove_unknown': {'type': 'BOOLEAN',
                            'description': '이름 없는 물체(화면의 회색·하얀 상자, unknown_obstacles)를 모두 지울 때 true'},
     }}},
    {'name': 'go_now',
     'description': '지금 경로로 묻지 않고 바로 움직인다. 물체 경로는 만들거나 고칠 때마다 자동으로 검증되므로 다시 묻지 않는다. '
                    '예: "이대로 가자", "이대로 가", "바로 가", "출발해"'},
]
NAMES = {d['name'] for d in DECLARATIONS}
EDIT_FUNCTIONS = {'move_here', 'move_region'}
MOTION_FUNCTIONS = {'stop_motion', 'continue_motion', 'go_back', 'edit_return_path', 'new_target'}


class AmountLadder:
    """직전 수정(함수, 인자, 단계)을 기억해 "조금만 더"·"좀 덜"을 조금 ↔ 보통 ↔ 많이 한 단계씩 바꾼다."""

    def __init__(self, amount_cm: dict[str, float]) -> None:
        self.amount_cm = amount_cm
        self.last: tuple[str, dict[str, Any]] | None = None

    def level(self, args: dict[str, Any]) -> str:
        if 'distance_cm' in args:  # 숫자로 말한 거리는 가장 가까운 단계로 본다
            return min(AMOUNTS, key=lambda a: abs(self.amount_cm[a] - float(args['distance_cm'])))
        return args['amount']

    def remember(self, name: str, args: dict[str, Any]) -> None:
        self.last = (name, {k: v for k, v in args.items() if k != 'distance_cm'} | {'amount': self.level(args)})

    def forget(self) -> None:
        self.last = None

    def step(self, change: str) -> tuple[str, dict[str, Any], str] | str:
        """(함수, 새 인자, 이전 단계) 또는 실패 이유."""
        if self.last is None:
            return 'no_last_move'
        if change not in ('more', 'less'):
            return 'bad_change'
        name, args = self.last
        i = AMOUNTS.index(args['amount']) + (1 if change == 'more' else -1)
        if i >= len(AMOUNTS):
            return 'already_max'
        if i < 0:
            return 'already_min'
        return name, dict(args, amount=AMOUNTS[i]), args['amount']


def tools_setup() -> list[dict[str, Any]]:
    return [{'functionDeclarations': DECLARATIONS}]


class FakeEditor:
    def __init__(self, amount_cm: dict[str, float], fail_mode: bool, fail_reason: str) -> None:
        self.amount_cm = amount_cm
        self.fail_mode = fail_mode
        self.fail_reason = fail_reason
        self.ladder = AmountLadder(amount_cm)

    def handle(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in NAMES:
            return {'status': 'error', 'reason': f'unknown_function:{name}'}
        if name == 'adjust_amount':
            step = self.ladder.step(args.get('change'))
            if isinstance(step, str):
                return {'status': 'failed', 'reason': step}
            move, new_args, old = step
            result = self.handle(move, new_args)
            if result.get('status') == 'applied':
                result['replaced_cm'] = _number(self.amount_cm[old])  # 직전 수정은 취소하고 이 양으로 다시 옮김
            return result
        if name not in EDIT_FUNCTIONS:
            self.ladder.forget()
        if name in EDIT_FUNCTIONS:
            bad = _check_args(name, args)
            if bad:
                return {'status': 'error', 'reason': bad}
            if self.fail_mode:
                return {'status': 'failed', 'reason': self.fail_reason}
            self.ladder.remember(name, args)
            result = {'status': 'applied',
                      'target': 'here' if name == 'move_here' else args['region'],
                      'direction': args['direction'],
                      'moved_cm': _number(_distance(args, self.amount_cm)),
                      'path': 'both'}
            return result
        return {'status': 'applied'}


def _check_args(name: str, args: dict[str, Any]) -> str:
    if args.get('direction') not in DIRECTIONS:
        return 'bad_direction'
    if args.get('amount') not in AMOUNTS:
        return 'bad_amount'
    if name == 'move_region' and args.get('region') not in REGIONS:
        return 'bad_region'
    if 'distance_cm' in args:
        d = args['distance_cm']
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 < d <= MAX_DISTANCE_CM:
            return 'bad_distance'
    return ''


def _distance(args: dict[str, Any], amount_cm: dict[str, float]) -> float:
    if 'distance_cm' in args:
        return round(float(args['distance_cm']), 1)
    return amount_cm[args['amount']]


def _number(value: float) -> float | int:
    return int(value) if float(value).is_integer() else value


def format_call(name: str, args: dict[str, Any]) -> str:
    return f'{name}({", ".join(f"{k}={v}" for k, v in args.items())})'
