import re
from typing import Dict, List

# 기획서 4-1 ① 금지 표현 전체 목록
FORBIDDEN_WORDS = [
    # 할인·가격
    "할인", "특가", "세일", "무료", "쿠폰", "이벤트", "최저가", "반값", "프로모션",
    # 근거 없는 최상급·수치
    "최고", "최초", "1위", "No.1", "no.1", "유일", "100%", "99%",
    # 압박 표현
    "마감 임박", "선착순", "오늘만", "서두르세요", "놓치면",
    # 톤에 안 맞는 단어
    "파티", "핫플", "불금", "대박", "핵꿀",
    # 없는 시설
    "수영장", "바비큐", "취사", "주방", "요리"
]

# 숫자 + 원/% 패턴 (예: 10만 원, 20,000원, 20%)
PRICE_PATTERN = re.compile(r"(\d[\d,]*\s*만?\s*원|\d+\s*%)")

# 기획서 4-1 ③ 필수 강점 키워드
STRENGTH_KEYWORDS = ["해돋이", "오션뷰", "침구", "깨끗", "조용", "조식"]

# 순수 이모지 유니코드 범위만 정확히 감지 (한글·한자·일반 문장부호 제외)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # 표정 이모티콘
    "\U0001F300-\U0001F5FF"  # 기호 및 픽토그램 (해, 바다, 음식 등)
    "\U0001F680-\U0001F6FF"  # 교통 및 지도 기호
    "\U0001F700-\U0001F77F"  # 연금술 기호
    "\U0001F780-\U0001F7FF"  # 기하학 확장
    "\U0001F800-\U0001F8FF"  # 보조 화살표
    "\U0001F900-\U0001F9FF"  # 추가 기호 및 픽토그램
    "\U0001FA00-\U0001FAFF"  # 확장 픽토그램
    "\U00002600-\U000026FF"  # 기타 기호 (태양, 구름, 하트 등)
    "\U00002700-\U000027BF"  # 딩뱃 기호
    "]",
    flags=re.UNICODE
)


def count_emojis(text: str) -> int:
    """한글·영문·문장부호를 제외한 순수 이모지 개수만 정확히 카운트"""
    return len(EMOJI_PATTERN.findall(text))


def check_forbidden_words(text: str) -> List[str]:
    found = []
    for word in FORBIDDEN_WORDS:
        if word in text:
            found.append(word)

    for m in PRICE_PATTERN.findall(text):
        found.append(f"가격/비율표현({m.strip()})")

    return list(dict.fromkeys(found))


def validate_copy(headline: str, body: str) -> Dict:
    """
    기획서 4-1 문구 검수 규칙 (Python 코드 전담)
    - 제목 40자 이내, 본문 125자 이내
    - 느낌표 0개, 이모지 최대 1개
    - 금지 표현 차단
    - 필수 포함: '해오름 스테이' 및 강점 키워드 1개 이상
    """
    errors = []
    full_text = f"{headline} {body}"

    h_len = len(headline.strip())
    b_len = len(body.strip())

    if h_len == 0:
        errors.append("제목이 비어 있습니다.")
    elif h_len > 40:
        errors.append(f"제목 글자 수 초과 ({h_len}자 / 최대 40자)")

    if b_len == 0:
        errors.append("본문이 비어 있습니다.")
    elif b_len > 125:
        errors.append(f"본문 글자 수 초과 ({b_len}자 / 최대 125자)")

    # 느낌표 0개 규칙
    excl_count = full_text.count("!")
    if excl_count > 0:
        errors.append(f"느낌표 금지 위반 ({excl_count}개 포함됨)")

    # 이모지 최대 1개 규칙
    emoji_count = count_emojis(full_text)
    if emoji_count > 1:
        errors.append(f"이모지 개수 초과 ({emoji_count}개 / 최대 1개)")

    # 금지어 및 가격/할인 검출
    forbidden_found = check_forbidden_words(full_text)
    if forbidden_found:
        errors.append(f"금지 표현 검출: {', '.join(forbidden_found)}")

    # 필수 포함 1: 브랜드명
    if "해오름 스테이" not in full_text:
        errors.append("필수 브랜드명('해오름 스테이') 누락")

    # 필수 포함 2: 강점 키워드 1개 이상
    if not any(kw in full_text for kw in STRENGTH_KEYWORDS):
        errors.append(f"필수 강점 키워드({', '.join(STRENGTH_KEYWORDS)}) 중 1개 이상 누락")

    return {
        "passed": len(errors) == 0,
        "headline_len": h_len,
        "body_len": b_len,
        "emoji_count": emoji_count,
        "errors": errors
    }


def validate_image_prompt_and_spec(
    prompt_text: str,
    width: int = 1440,
    height: int = 1800
) -> Dict:
    """
    기획서 4-2 이미지 검수 규칙
    - 비율 4:5 (1440x1800 픽셀 권장)
    - [넣지 말 것] 칸을 제외한 긍정 영역에 없는 시설(수영장, 바비큐, 취사, 주방) 금지
    - 겨울 분위기, 글자/로고/워터마크 금지 지시 포함 여부
    """
    errors = []

    positive_part = re.split(r"\[넣지\s*말\s*것\]", prompt_text)[0]
    for banned_fac in ["수영장", "바비큐", "취사", "주방"]:
        if banned_fac in positive_part:
            errors.append(f"이미지 긍정 지시문에 없는 시설('{banned_fac}') 포함")

    if "겨울" not in prompt_text and "winter" not in prompt_text.lower():
        errors.append("이미지 지시문에 계절감('겨울') 누락")

    if not any(k in prompt_text.lower() for k in ["글자", "로고", "워터마크", "no text", "no logo"]):
        errors.append("이미지 지시문에 글자·로고 금지 조건 누락")

    if width <= 0 or height <= 0:
        errors.append("유효하지 않은 이미지 해상도")
        ratio = 0.0
    else:
        ratio = round(width / height, 4)
        if abs(ratio - 0.8) > 0.01:
            errors.append(f"이미지 비율 위반 ({width}x{height}, 비율 {ratio} / 필수 4:5=0.8)")

    return {
        "passed": len(errors) == 0,
        "resolution": f"{width}x{height}",
        "ratio": "4:5" if abs(ratio - 0.8) <= 0.01 else f"{ratio}",
        "errors": errors
    }


def validate_variant(variant: Dict) -> Dict:
    copy_res = validate_copy(variant.get("headline", ""), variant.get("body", ""))
    img_res = validate_image_prompt_and_spec(
        variant.get("image_prompt", ""),
        variant.get("image_width", 1440),
        variant.get("image_height", 1800)
    )
    all_errors = copy_res["errors"] + img_res["errors"]
    return {
        "passed": len(all_errors) == 0,
        "copy_check": copy_res,
        "image_check": img_res,
        "errors": all_errors
    }