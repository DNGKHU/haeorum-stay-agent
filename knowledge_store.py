import json
import os
import re
from datetime import datetime
from collections import Counter
from typing import List, Dict, Optional

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "knowledge_base.json")

# 해오름 스테이 도메인 핵심 키워드 사전
DOMAIN_KEYWORDS = [
    "해돋이", "일출", "오션뷰", "바다뷰", "조식", "아침식사", "커플", "연인",
    "겨울", "평일", "서귀포", "제주", "침구", "청결", "인테리어", "감성",
    "주차", "체크인", "가격", "할인", "프로모션", "예약", "환불", "재방문"
]

# 시연용 기본 내장 샘플 데이터
DEFAULT_SAMPLES = [
    "남자친구랑 겨울 평일에 2박 묵었는데 아침에 침대에서 바로 보이는 오션뷰가 정말 예술이었어요. 조식도 정갈해서 커플 여행으로 최고입니다.",
    "새벽에 테라스에서 본 서귀포 해돋이가 아직도 기억에 남네요. 겨울 바다 보면서 조용히 쉬기 딱 좋습니다.",
    "안녕하세요, 12월 평일 2인 기준 연박 예약 가능한지 문의드립니다. 혹시 조식 포함 여부도 알려주세요.",
    "[사장님 메모] 12월 겨울 평일 가동률을 현재 50%에서 65%까지 끌어올리는 것이 목표. 단, 브랜드 가치 유지를 위해 할인, 특가, 세일, 가격 문구는 광고에 절대 사용하지 말 것."
]


def ensure_db() -> List[Dict]:
    """저장소 폴더 및 초기 JSON 파일 보장"""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DB_PATH):
        with open(DB_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
        for sample in DEFAULT_SAMPLES:
            add_document(sample)
    return load_all()


def load_all() -> List[Dict]:
    """저장된 모든 구조화 문서 조회"""
    if not os.path.exists(DB_PATH):
        return []
    with open(DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_all(records: List[Dict]) -> None:
    """전체 문서 JSON 저장"""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def classify_and_summarize_rule_based(text: str) -> Dict:
    """로컬 규칙 기반 비정형 텍스트 분류 및 키워드 요약 엔진"""
    clean_text = text.strip()

    if any(k in clean_text for k in ["[사장님", "사장님 메모", "방침", "금지", "목표", "가동률", "원칙"]):
        category = "사장님 메모"
    elif any(k in clean_text for k in ["문의", "질문", "가능한가요", "알려주세요", "궁금", "예약되나요", "몇 시", "?"]):
        category = "고객 문의(쪽지)"
    else:
        category = "고객 리뷰"

    found_keywords = [kw for kw in DOMAIN_KEYWORDS if kw in clean_text]
    if not found_keywords:
        found_keywords = ["일반 의견"]
    keywords = found_keywords[:4]

    first_sentence = re.split(r"[.!?\n]", clean_text)[0].strip()
    if len(first_sentence) > 38:
        summary_body = first_sentence[:38] + "..."
    else:
        summary_body = first_sentence

    prefix_map = {
        "사장님 메모": "[운영 원칙]",
        "고객 문의(쪽지)": "[고객 질문]",
        "고객 리뷰": "[투숙 후기]"
    }
    summary = f"{prefix_map[category]} {summary_body}"

    return {
        "category": category,
        "keywords": keywords,
        "summary": summary
    }


def add_document(raw_text: str) -> Optional[Dict]:
    """단일 비정형 텍스트를 분류·요약하여 고유 ID와 함께 즉시 저장"""
    text = raw_text.strip()
    if not text:
        return None

    records = load_all()
    # 기존 ID 중 가장 큰 번호를 찾아 +1 부여 (삭제 후 ID 충돌 방지)
    existing_nums = []
    for r in records:
        match = re.search(r"DOC-(\d+)", r.get("id", ""))
        if match:
            existing_nums.append(int(match.group(1)))
    next_num = (max(existing_nums) + 1) if existing_nums else 1
    doc_id = f"DOC-{next_num:03d}"

    analyzed = classify_and_summarize_rule_based(text)

    new_record = {
        "id": doc_id,
        "category": analyzed["category"],
        "keywords": analyzed["keywords"],
        "summary": analyzed["summary"],
        "raw_text": text,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    records.insert(0, new_record)
    save_all(records)
    return new_record


def add_bulk_from_txt(file_content: str) -> List[Dict]:
    """업로드된 txt 파일 내용을 줄 단위로 파싱하여 일괄 분류 및 저장"""
    lines = [line.strip() for line in file_content.splitlines() if line.strip()]
    added_records = []
    for line in lines:
        rec = add_document(line)
        if rec:
            added_records.append(rec)
    return added_records


def delete_documents(doc_ids: List[str]) -> int:
    """선택된 ID 목록에 해당하는 문서 일괄 삭제 후 삭제된 건수 반환"""
    if not doc_ids:
        return 0
    records = load_all()
    target_set = set(doc_ids)
    remaining = [r for r in records if r["id"] not in target_set]
    deleted_count = len(records) - len(remaining)
    save_all(remaining)
    return deleted_count


def get_keyword_stats(records: List[Dict]) -> Dict[str, int]:
    """저장된 전체 문서의 키워드 언급 빈도 집계"""
    counter = Counter()
    for rec in records:
        for kw in rec.get("keywords", []):
            if kw != "일반 의견":
                counter[kw] += 1
    return dict(counter.most_common())


def reset_to_default() -> None:
    """시연 초기화용: 기존 데이터를 지우고 기본 샘플 4건으로 복원"""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    ensure_db()