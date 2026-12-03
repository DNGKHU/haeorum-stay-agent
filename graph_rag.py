import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
import requests
from dotenv import load_dotenv
import knowledge_store as ks

load_dotenv(override=True)

GRAPH_CACHE_PATH = os.path.join("data", "graph_triples_cache.json")
GRAPH_PERF_PATH = os.path.join("data", "graph_performance_memory.json")
TEXT_MODEL = os.getenv("OPENAI_TEXT_MODEL", "gpt-4.1-nano").strip() or "gpt-4.1-nano"


def classify_openai_error(status_code: int, body_text: str) -> str:
    """OpenAI HTTP 에러 응답을 사람이 이해하기 쉬운 상태 라벨로 분류"""
    low = body_text.lower()
    if status_code == 429 and ("insufficient_quota" in low or "quota" in low or "billing" in low):
        return "API 키 있음 · 크레딧/잔액 부족 (HTTP 429)"
    if status_code == 429:
        return "API 키 있음 · 호출 한도 초과 (HTTP 429 Rate Limit)"
    if status_code == 401:
        return "API 키 있음 · 유효하지 않은 키 (HTTP 401)"
    if status_code == 404:
        return "API 키 있음 · 모델 접근 권한 없음 (HTTP 404)"
    return f"API 키 있음 · 호출 오류 (HTTP {status_code})"


def _call_openai_json(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 350
) -> Tuple[Optional[Dict[str, Any]], str]:
    """초저비용 JSON 응답 전용 호출기: (결과 dict, 상태 라벨) 반환"""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None, "OPENAI_API_KEY 미입력"

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_status = "API 호출 실패"

    for model_name in [TEXT_MODEL, "gpt-4o-mini"]:
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "max_tokens": max_tokens
                },
                timeout=25
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                usage = data.get("usage", {})
                parsed["_token_usage"] = {
                    "model": model_name,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)
                }
                return parsed, f"정상 연결 ({model_name})"
            else:
                last_status = classify_openai_error(resp.status_code, resp.text)
                if resp.status_code in {401, 429}:
                    break
        except Exception as e:
            last_status = f"API 키 있음 · 네트워크 오류 ({str(e)[:40]})"
            continue

    return None, last_status


def _load_triple_cache() -> Dict[str, Any]:
    if not os.path.exists(GRAPH_CACHE_PATH):
        return {}
    try:
        with open(GRAPH_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_triple_cache(cache: Dict[str, Any]) -> None:
    os.makedirs("data", exist_ok=True)
    with open(GRAPH_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _local_rule_triples(doc: Dict[str, Any]) -> List[Dict[str, str]]:
    """API 미연결/잔액 부족 시 실제로 문장에서 타깃·강점·불만·정책 관계를 풍부하게 뽑아내는 로컬 엔진"""
    doc_id = doc["id"]
    text = doc["raw_text"]
    triples: List[Dict[str, str]] = []

    # 1. 주체(타깃/객실) 판별
    if any(k in text for k in ["연인", "커플", "남자친구", "여자친구", "둘만", "결혼기념일", "데이트"]):
        target = "20~30대 연인"
    elif any(k in text for k in ["가족", "부모님", "아이"]):
        target = "가족 여행객"
    elif any(k in text for k in ["혼자", "혼여행"]):
        target = "1인 여행객"
    else:
        target = "평일 방문객"

    # 2. 강점 사전 확장 매칭
    strength_rules = {
        "해돋이 오션뷰": ["해돋이", "일출", "해가 뜨", "해 뜨는", "아침 해"],
        "오션뷰": ["오션뷰", "바다뷰", "바다가 전부", "바다를 보며", "바다 전망", "통유리"],
        "호텔급 침구": ["침구", "푹 잤", "매트리스", "포근"],
        "청결·쾌적함": ["깨끗", "깔끔", "청결", "정돈"],
        "조용한 휴식": ["조용", "파도 소리", "한적", "쉼표", "여유"],
        "갓 구운 조식": ["조식", "크루아상", "갓 구운 빵", "아침 빵", "커피", "크로플"],
        "루프탑·야경": ["루프탑", "별이", "별보기", "야경", "테라스"],
        "3층 오션뷰 객실": ["301호", "302호", "3층"]
    }
    for s_name, kws in strength_rules.items():
        if any(k in text for k in kws):
            triples.append({
                "subject": target,
                "relation": "선호함",
                "object": s_name,
                "node_type": "strength",
                "source": doc_id
            })

    # 3. 통제불가 불만 매칭 (광고 소구점 제외 대상)
    unctrl_rules = {
        "좁은 진입로": ["진입로", "들어가는 길", "골목길"],
        "먼 편의점": ["편의점", "마트가 멀"],
        "어두운 산책길": ["산책길", "어두워서", "가로등"],
        "취사 불가": ["취사가 안", "취사 불가", "고기 구워", "바비큐 안"]
    }
    for c_name, kws in unctrl_rules.items():
        if any(k in text for k in kws):
            triples.append({
                "subject": doc_id,
                "relation": "통제불가 불만(광고제외)",
                "object": c_name,
                "node_type": "complaint_uncontrollable",
                "source": doc_id
            })

    # 4. 운영 방침/금지 정책 매칭
    if "할인" in text and any(k in text for k in ["금지", "하지 않", "절대", "안 함"]):
        triples.append({
            "subject": "운영 방침",
            "relation": "금지함",
            "object": "할인·가격 소구",
            "node_type": "policy",
            "source": doc_id
        })
    if any(k in text for k in ["평일", "가동률", "공실"]):
        triples.append({
            "subject": "해오름 스테이",
            "relation": "타깃 집중",
            "object": "평일 객실 가동률 개선",
            "node_type": "target",
            "source": doc_id
        })

    # 5. 사전에 없는 새로운 문장일 경우 명사구/키워드 기반 동적 관계 생성
    if not triples:
        kws = doc.get("keywords") or [w.strip(".,!?") for w in text.split() if len(w.strip(".,!?")) >= 2][:3]
        for kw in kws:
            triples.append({
                "subject": target,
                "relation": "언급함",
                "object": kw,
                "node_type": "strength",
                "source": doc_id
            })

    return triples


def _extract_triples_for_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """단일 문서에서 엔티티·관계 트리플을 LLM으로 동적 추출 (실패 시 로컬 규칙 엔진 즉시 가동)"""
    sys_prompt = (
        "숙소 데이터에서 지식 그래프 트리플을 추출해 JSON으로만 답해.\n"
        "규칙:\n"
        "1. triples: [{\"s\":\"주체\",\"r\":\"관계\",\"o\":\"대상\",\"type\":\"strength|complaint_uncontrollable|complaint_fixable|policy|target\"}]\n"
        "2. 진입로, 편의점 거리, 주변 상권, 날씨 등 숙소가 당장 바꿀 수 없는 불만은 complaint_uncontrollable로 분류.\n"
        "3. 할인 금지 등 운영 제약은 policy로 분류.\n"
        '출력 예: {"triples":[{"s":"연인","r":"선호함","o":"루프탑 별보기","type":"strength"}]}'
    )
    usr_prompt = f"[{doc['id']} / {doc['category']}] {doc['raw_text']}"
    res, api_status = _call_openai_json(sys_prompt, usr_prompt, max_tokens=280)

    if res and isinstance(res.get("triples"), list) and len(res["triples"]) > 0:
        cleaned = []
        for t in res["triples"]:
            if all(k in t for k in ("s", "r", "o")):
                cleaned.append({
                    "subject": str(t["s"]).strip(),
                    "relation": str(t["r"]).strip(),
                    "object": str(t["o"]).strip(),
                    "node_type": str(t.get("type", "strength")).strip(),
                    "source": doc["id"]
                })
        return {
            "triples": cleaned,
            "extractor": f"LLM 동적 추출 ({api_status})",
            "api_status": api_status,
            "usage": res.get("_token_usage", {})
        }

    return {
        "triples": _local_rule_triples(doc),
        "extractor": f"로컬 규칙 추출 ({api_status})",
        "api_status": api_status,
        "usage": {}
    }


def save_performance_to_graph(analysis_result: Dict[str, Any], second_plan: Dict[str, Any]) -> None:
    os.makedirs("data", exist_ok=True)
    win_key = analysis_result["winner"]
    lose_key = "A" if win_key == "B" else "B"
    win_data = analysis_result["variants"][win_key]
    lose_data = analysis_result["variants"][lose_key]

    graph_memory = {
        "has_past_campaign": True,
        "campaign_name": "직전 캠페인",
        "winner_variant": win_key,
        "winner_concept": win_data.get("컨셉", f"시안 {win_key}"),
        "winner_ctr": win_data["CTR(%)"],
        "winner_bookings": win_data["예약(건)"],
        "winner_cpa": win_data["예약당비용(원)"],
        "loser_variant": lose_key,
        "loser_concept": lose_data.get("컨셉", f"시안 {lose_key}"),
        "loser_ctr": lose_data["CTR(%)"],
        "loser_bookings": lose_data["예약(건)"],
        "loser_cpa": lose_data["예약당비용(원)"],
        "occupancy_pct": analysis_result["occupancy_pct"],
        "target_occupancy_pct": analysis_result["target_occupancy_pct"],
        "shortfall_rooms": analysis_result["shortfall_rooms"],
        "learning_note": second_plan["learning_note"]
    }
    with open(GRAPH_PERF_PATH, "w", encoding="utf-8") as f:
        json.dump(graph_memory, f, ensure_ascii=False, indent=2)


def load_performance_from_graph() -> Optional[Dict[str, Any]]:
    if not os.path.exists(GRAPH_PERF_PATH):
        return None
    try:
        with open(GRAPH_PERF_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not data.get("has_past_campaign"):
            return None

        win_v = data.get("winner_variant", "B")
        lose_v = data.get("loser_variant", "A")
        data["winner_concept"] = data.get("winner_concept") or data.get("winner_type") or f"시안 {win_v}"
        data["loser_concept"] = data.get("loser_concept") or data.get("loser_type") or f"시안 {lose_v}"
        data.setdefault("loser_ctr", 0.0)
        data.setdefault("loser_bookings", 0)
        data.setdefault("winner_ctr", 0.0)
        data.setdefault("winner_bookings", 0)
        data.setdefault("winner_cpa", 0)
        return data
    except Exception:
        return None


def clear_performance_graph() -> None:
    if os.path.exists(GRAPH_PERF_PATH):
        os.remove(GRAPH_PERF_PATH)


def clear_triple_cache() -> None:
    if os.path.exists(GRAPH_CACHE_PATH):
        os.remove(GRAPH_CACHE_PATH)


def build_knowledge_graph() -> Dict[str, Any]:
    records = ks.load_all()
    cache = _load_triple_cache()
    cache_updated = False
    new_tokens = 0
    has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
    latest_api_status = "OPENAI_API_KEY 미입력" if not has_key else "캐시 연결됨"

    all_triples: List[Dict[str, str]] = []
    strength_counter: Counter = Counter()
    strength_sources: Dict[str, List[str]] = {}
    excluded_complaints: Counter = Counter()
    policies: List[str] = []

    active_ids = {r["id"] for r in records}
    for cached_id in list(cache.keys()):
        if cached_id not in active_ids:
            del cache[cached_id]
            cache_updated = True

    for rec in records:
        doc_id = rec["id"]
        cached_entry = cache.get(doc_id)
        is_empty_cache = not cached_entry or len(cached_entry.get("triples", [])) == 0
        is_fallback_cached = cached_entry and "로컬" in cached_entry.get("extractor", "")

        if is_empty_cache or cached_entry.get("raw_text") != rec["raw_text"] or (is_fallback_cached and has_key):
            extracted = _extract_triples_for_doc(rec)
            latest_api_status = extracted.get("api_status", latest_api_status)
            cache[doc_id] = {
                "raw_text": rec["raw_text"],
                "triples": extracted["triples"],
                "extractor": extracted["extractor"]
            }
            cache_updated = True
            u = extracted.get("usage", {})
            new_tokens += u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)

            if "크레딧/잔액 부족" in latest_api_status or "유효하지 않은 키" in latest_api_status:
                for rem_rec in records:
                    rem_id = rem_rec["id"]
                    if rem_id not in cache or len(cache[rem_id].get("triples", [])) == 0 or "로컬" in cache[rem_id].get("extractor", ""):
                        cache[rem_id] = {
                            "raw_text": rem_rec["raw_text"],
                            "triples": _local_rule_triples(rem_rec),
                            "extractor": f"로컬 규칙 추출 ({latest_api_status})"
                        }
                break
        else:
            ext_label = cached_entry.get("extractor", "")
            if "크레딧/잔액 부족" in ext_label or "유효하지 않은 키" in ext_label or "미입력" in ext_label:
                latest_api_status = ext_label
            elif "LLM 동적 추출" in ext_label:
                latest_api_status = ext_label

        for t in cache[doc_id]["triples"]:
            all_triples.append(t)
            ntype = t.get("node_type", "strength")
            obj = t["object"]
            if ntype == "strength":
                strength_counter[obj] += 1
                strength_sources.setdefault(obj, [])
                if doc_id not in strength_sources[obj]:
                    strength_sources[obj].append(doc_id)
            elif ntype == "complaint_uncontrollable":
                excluded_complaints[obj] += 1
            elif ntype == "policy":
                policy_str = f"{t['subject']} -> {t['relation']} -> {obj}"
                if policy_str not in policies:
                    policies.append(policy_str)

    if cache_updated:
        _save_triple_cache(cache)

    past_perf = load_performance_from_graph()
    if past_perf:
        all_triples.insert(0, {
            "subject": past_perf.get("campaign_name", "직전 캠페인"),
            "relation": f"승리(CTR {past_perf['winner_ctr']}%, 예약 {past_perf['winner_bookings']}건)",
            "object": past_perf["winner_concept"],
            "node_type": "performance_win",
            "source": "성과 CSV 분석"
        })
        all_triples.insert(1, {
            "subject": past_perf.get("campaign_name", "직전 캠페인"),
            "relation": f"열세(CTR {past_perf['loser_ctr']}%, 예약 {past_perf['loser_bookings']}건)",
            "object": past_perf["loser_concept"],
            "node_type": "performance_loss",
            "source": "성과 CSV 분석"
        })

    ranked_strengths = [
        {
            "강점 노드": name,
            "연결 빈도": cnt,
            "근거 문서": ", ".join(strength_sources.get(name, [])[:5])
        }
        for name, cnt in strength_counter.most_common()
    ]

    return {
        "triples": all_triples,
        "ranked_strengths": ranked_strengths,
        "excluded_complaints": dict(excluded_complaints),
        "policies": policies,
        "past_performance": past_perf,
        "total_docs": len(records),
        "new_tokens_used": new_tokens,
        "api_status": latest_api_status
    }


def query_planning_context() -> Dict[str, Any]:
    kg = build_knowledge_graph()
    past = kg["past_performance"]
    top_strengths = [item["강점 노드"] for item in kg["ranked_strengths"][:5]]

    evidence_ids = []
    for item in kg["ranked_strengths"][:4]:
        for d in item["근거 문서"].split(", "):
            if d and d not in evidence_ids:
                evidence_ids.append(d)
    if past:
        evidence_ids.append("성과 CSV 분석")

    return {
        "is_second_round": past is not None,
        "top_strengths": top_strengths,
        "strength_stats": kg["ranked_strengths"][:6],
        "excluded_complaints": list(kg["excluded_complaints"].keys()),
        "policies": kg["policies"],
        "past_performance": past,
        "evidence_ids": evidence_ids,
        "triples_count": len(kg["triples"]),
        "api_status": kg["api_status"]
    }