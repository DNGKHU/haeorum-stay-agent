import base64
import json
import os
import time
from typing import Dict, Optional, Tuple
import requests
from PIL import Image, ImageDraw
from dotenv import load_dotenv
import validators as val
import graph_rag as grag

load_dotenv(override=True)

ASSETS_DIR = os.path.join("data", "generated_images")
TEXT_MODEL = os.getenv("OPENAI_TEXT_MODEL", "gpt-4.1-nano").strip() or "gpt-4.1-nano"


def has_llm_keys() -> Dict[str, bool]:
    return {"openai": bool(os.getenv("OPENAI_API_KEY", "").strip())}


def _call_llm_json(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 900
) -> Tuple[Optional[Dict], str]:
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
                    "temperature": 0.7,
                    "max_tokens": max_tokens
                },
                timeout=35
            )
            if resp.status_code == 200:
                data = resp.json()
                parsed = json.loads(data["choices"][0]["message"]["content"])
                usage = data.get("usage", {})
                parsed["_usage"] = {
                    "model": model_name,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)
                }
                return parsed, f"실시간 LLM 추론 ({model_name})"
            else:
                last_status = grag.classify_openai_error(resp.status_code, resp.text)
                if resp.status_code in {401, 429}:
                    break
        except Exception as e:
            last_status = f"API 키 있음 · 네트워크 오류 ({str(e)[:40]})"
            continue

    return None, last_status


def _generate_image_via_openai(
    prompt_text: str,
    variant_key: str,
    version_tag: str
) -> Tuple[Optional[str], str]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None, "OPENAI_API_KEY 미입력"

    os.makedirs(ASSETS_DIR, exist_ok=True)
    raw_path = os.path.join(ASSETS_DIR, f"haeorum_{variant_key}_{version_tag}_raw.png")
    final_path = os.path.join(ASSETS_DIR, f"haeorum_{variant_key}_{version_tag}.png")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = "호출 실패"

    for img_model in ["gpt-image-2.5-flare", "gpt-image-2.6-flare", "gpt-image-2"]:
        payload = {
            "model": img_model,
            "prompt": prompt_text,
            "size": "1024x1536",
            "quality": "low"
        }
        try:
            resp = requests.post(
                "https://api.openai.com/v1/images/generations",
                headers=headers,
                json=payload,
                timeout=60
            )
            if resp.status_code == 200:
                item = resp.json()["data"][0]
                if "b64_json" in item:
                    with open(raw_path, "wb") as f:
                        f.write(base64.b64decode(item["b64_json"]))
                elif "url" in item:
                    with open(raw_path, "wb") as f:
                        f.write(requests.get(item["url"], timeout=30).content)
                else:
                    last_err = "응답 이미지 데이터 없음"
                    continue

                with Image.open(raw_path) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    target_ratio = 1440 / 1800
                    if (w / h) > target_ratio:
                        new_w = int(h * target_ratio)
                        left = (w - new_w) // 2
                        im = im.crop((left, 0, left + new_w, h))
                    else:
                        new_h = int(w / target_ratio)
                        top = (h - new_h) // 2
                        im = im.crop((0, top, w, top + new_h))
                    im = im.resize((1440, 1800), Image.Resampling.LANCZOS)
                    im.save(final_path, format="PNG")
                return final_path, img_model
            else:
                last_err = grag.classify_openai_error(resp.status_code, resp.text)
                if resp.status_code in {401, 429}:
                    break
        except Exception as e:
            last_err = f"API 키 있음 · 네트워크 오류 ({str(e)[:40]})"
            continue

    return None, last_err


def _generate_fallback_placeholder_image(variant_key: str, concept_text: str, version_tag: str) -> str:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    width, height = 1440, 1800
    file_path = os.path.join(ASSETS_DIR, f"haeorum_{variant_key}_{version_tag}.png")

    is_even = sum(ord(c) for c in version_tag) % 2 == 0
    bg_color = (224, 128, 86) if (variant_key == "A" and not is_even) else (64, 124, 160)
    accent = (255, 245, 228)

    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, width - 60, height - 60], outline=accent, width=8)
    draw.text((120, 130), f"HAEORUM STAY | VARIANT {variant_key} ({version_tag})", fill=accent)
    draw.text((120, 190), f"SPEC: {width}x{height}px (4:5) | PREVIEW IMAGE", fill=accent)
    draw.text((120, height - 170), concept_text[:45], fill=accent)
    img.save(file_path)
    return file_path


def _ensure_valid_image_prompt(raw_prompt: str, concept: str) -> str:
    p = raw_prompt.strip() if raw_prompt else f"겨울 아침 제주 서귀포 해오름 스테이 {concept} 장면, 4:5 세로 구도."
    if "겨울" not in p:
        p = "겨울 아침 분위기, " + p
    if not any(k in p for k in ["글자", "로고", "워터마크"]):
        p += " [넣지 말 것] 이미지 안에 글자, 로고, 워터마크, 사람 얼굴, 수영장, 바비큐, 주방 금지."
    return p


def _request_dynamic_plan_from_llm(
    campaign_goal: str,
    target_audience: str,
    budget_total: int,
    rag_ctx: Dict
) -> Tuple[Optional[Dict], str]:
    is_second = rag_ctx["is_second_round"]
    past = rag_ctx.get("past_performance")

    sys_prompt = (
        "너는 제주 서귀포 펜션 '해오름 스테이'의 퍼포먼스 마케팅 전략가야. "
        "반드시 제공된 [그래프 근거]와 [지난 성과]만 근거로 추론해서 JSON으로만 답해.\n"
        "[카피 엄수 규칙]\n"
        "- 차분하고 감성적인 존댓말('~해요'), 느낌표(!) 0개, 이모지 최대 1개.\n"
        "- 제목 40자 이내, 본문 125자 이내.\n"
        "- '해오름 스테이'를 제목이나 본문에 반드시 포함.\n"
        "- 해돋이, 오션뷰, 침구, 깨끗, 조용, 조식 중 1개 이상 포함.\n"
        "- 금지어: 할인, 특가, 세일, %, 가격(원), 무료, 쿠폰, 이벤트, 최저가, 최고, 최초, 1위, No.1, 유일, "
        "마감 임박, 선착순, 오늘만, 서두르세요, 놓치면, 파티, 핫플, 불금, 대박, 수영장, 바비큐, 취사, 주방, 요리.\n"
        "JSON 스키마:\n"
        '{"strategy_summary":"...","core_message":"...","reasoning_path":["...","..."],'
        '"A":{"concept":"...","headline":"...","body":"...","image_prompt":"..."},'
        '"B":{"concept":"...","headline":"...","body":"...","image_prompt":"..."}}'
    )

    context_lines = [
        f"- 캠페인 목표: {campaign_goal}",
        f"- 핵심 타깃: {target_audience}",
        f"- 총 예산: {budget_total:,}원",
        f"- 그래프 강점 통계: {json.dumps(rag_ctx['strength_stats'], ensure_ascii=False)}",
        f"- 광고 제외 불만(통제불가): {', '.join(rag_ctx['excluded_complaints']) or '없음'}",
        f"- 운영 제약(정책): {', '.join(rag_ctx['policies']) or '할인/가격 소구 금지'}"
    ]

    if is_second and past:
        context_lines.append(
            f"- [중요: 2차 기획 전환 조건] 직전 캠페인 실제 분석 결과: "
            f"승리 시안='{past['winner_concept']}'(CTR {past['winner_ctr']}%, 예약 {past['winner_bookings']}건, CPA {past['winner_cpa']:,}원), "
            f"열세 시안='{past['loser_concept']}'(CTR {past['loser_ctr']}%, 예약 {past['loser_bookings']}건). "
            f"현재 가동률 {past['occupancy_pct']}%(목표 {past['target_occupancy_pct']}%, 잔여 {past['shortfall_rooms']}실 부족). "
            "지시: 열세였던 컨셉 단독 소구를 버리고, 승리한 컨셉을 중심으로 시안 A와 B를 서로 다른 두 가지 세부 앵글로 재설계하라."
        )
    else:
        context_lines.append(
            "- [1차 초기 기획 지시] 그래프 상위 강점 중 서로 다른 두 가지 핵심 소구점을 뽑아 시안 A와 시안 B의 가설을 대조 설계하라."
        )

    return _call_llm_json(sys_prompt, "\n".join(context_lines), max_tokens=950)


def _repair_copy_with_llm(
    variant_key: str,
    concept: str,
    bad_headline: str,
    bad_body: str,
    errors: list
) -> Optional[Dict[str, str]]:
    sys_prompt = (
        "문구 검수 탈락 사유를 고쳐서 JSON만 출력해. 느낌표(!) 0개, 이모지 최대 1개, 제목 40자 이내, 본문 125자 이내, "
        "'해오름 스테이' 필수, 강점 키워드(해돋이/오션뷰/침구/깨끗/조용/조식) 1개 이상 필수, 할인/최고/수영장/바비큐 등 금지어 제거.\n"
        '출력: {"headline":"...","body":"..."}'
    )
    usr_prompt = f"컨셉: {concept}\n기존 제목: {bad_headline}\n기존 본문: {bad_body}\n탈락 사유: {', '.join(errors)}"
    parsed, _ = _call_llm_json(sys_prompt, usr_prompt, max_tokens=220)
    return parsed


def run_first_planning_and_generation(
    campaign_goal: str,
    target_audience: str,
    budget_total: int,
    simulate_violation_once: bool = False,
    round_num: int = 1,
    use_real_image_api: bool = False
) -> Dict:
    rag_ctx = grag.query_planning_context()
    is_second = rag_ctx["is_second_round"]
    llm_plan, api_status = _request_dynamic_plan_from_llm(campaign_goal, target_audience, budget_total, rag_ctx)

    token_info = llm_plan.get("_usage", {}) if llm_plan else {}
    top_s = rag_ctx["top_strengths"] or ["오션뷰", "조식", "해돋이", "침구"]

    if llm_plan and "A" in llm_plan and "B" in llm_plan:
        strategy_summary = llm_plan.get("strategy_summary", "")
        core_message = llm_plan.get("core_message", "")
        reasoning_path = llm_plan.get("reasoning_path", [])
        raw_variants = {"A": llm_plan["A"], "B": llm_plan["B"]}
        source_tag = api_status
    else:
        s1 = top_s[0] if len(top_s) > 0 else "해돋이 오션뷰"
        s2 = top_s[1] if len(top_s) > 1 else "조식"
        strategy_summary = f"로컬 폴백({api_status}): 그래프 상위 강점({s1}, {s2}) 기반으로 A/B 시안을 구성했습니다."
        core_message = f"해오름 스테이의 {s1}와 {s2} 경험"
        reasoning_path = [f"그래프 상위 강점 추출: {', '.join(top_s)}"]
        raw_variants = {
            "A": {
                "concept": f"{s1} 중심형",
                "headline": f"해오름 스테이, 평일 아침의 {s1[:10]}",
                "body": f"평일의 서귀포 바다는 더 조용해요. 해오름 스테이에서 {s1}의 여유를 천천히 느껴보세요.",
                "image_prompt": f"겨울 아침 제주 서귀포 해오름 스테이 객실의 {s1} 장면, 세로 4:5 구도."
            },
            "B": {
                "concept": f"{s2} 중심형",
                "headline": f"해오름 스테이에서 만나는 {s2[:10]}",
                "body": f"해오름 스테이 오션뷰 창가에서 갓 준비된 {s2}와 함께 조용한 평일 아침을 시작해요.",
                "image_prompt": f"겨울 아침 제주 서귀포 해오름 스테이 창가 테이블과 {s2} 장면, 세로 4:5 구도."
            }
        }
        source_tag = f"로컬 폴백 ({api_status})"

    variants = {}
    for key in ["A", "B"]:
        rv = raw_variants[key]
        concept = rv.get("concept", f"시안 {key}")
        version_tag = f"r{round_num}_{int(time.time()) % 10000}"

        if simulate_violation_once and key == "A":
            headline = "제주 최고 오션뷰! 평일 특가 20% 할인!"
            body = "서둘러 예약하세요! 바비큐와 수영장까지 즐길 수 있는 숙소입니다!"
        else:
            headline = rv.get("headline", "").strip()
            body = rv.get("body", "").strip()

        img_prompt = _ensure_valid_image_prompt(rv.get("image_prompt", ""), concept)

        if use_real_image_api:
            api_img, img_status = _generate_image_via_openai(img_prompt, key, version_tag)
            if api_img:
                image_path = api_img
                image_source = f"OpenAI {img_status} (low, 1440x1800)"
            else:
                image_path = _generate_fallback_placeholder_image(key, concept, version_tag)
                image_source = f"로컬 4:5 대체 ({img_status})"
        else:
            image_path = _generate_fallback_placeholder_image(key, concept, version_tag)
            image_source = "로컬 4:5 프리뷰 (이미지 API 절약 모드)"

        v_obj = {
            "variant_id": key,
            "concept_name": f"시안 {key}: {concept}",
            "raw_concept": concept,
            "headline": headline,
            "body": body,
            "image_prompt": img_prompt,
            "image_width": 1440,
            "image_height": 1800,
            "image_path": image_path,
            "copy_source": source_tag,
            "image_source": image_source,
            "attempt_logs": []
        }

        for attempt in range(1, 3):
            chk = val.validate_variant(v_obj)
            if chk["passed"]:
                v_obj["attempt_logs"].append(f"{attempt}차 검수 통과 ({source_tag})")
                break
            v_obj["attempt_logs"].append(f"{attempt}차 검수 탈락 -> 사유: {' / '.join(chk['errors'])} -> 자동 재작성")
            repaired = _repair_copy_with_llm(key, concept, v_obj["headline"], v_obj["body"], chk["errors"])
            if repaired:
                v_obj["headline"] = repaired.get("headline", v_obj["headline"]).strip()
                v_obj["body"] = repaired.get("body", v_obj["body"]).strip()
            else:
                v_obj["headline"] = f"해오름 스테이, 조용한 겨울 {top_s[0][:8]}"
                v_obj["body"] = f"해오름 스테이 오션뷰 객실에서 차분한 평일 아침과 {top_s[-1]}의 여유를 느껴보세요."

        v_obj["validation"] = val.validate_variant(v_obj)
        variants[key] = v_obj

    return {
        "round_num": round_num,
        "variant_rounds": {"A": round_num, "B": round_num},
        "plan": {
            "is_second_round": is_second,
            "round_label": "🔁 2차 캠페인 기획 (실제 성과 그래프 반영)" if is_second else "🌱 1차 캠페인 기획 (초기 지식 그래프 기반)",
            "strategy_summary": strategy_summary,
            "target_audience": target_audience,
            "budget_split": f"총 {budget_total:,}원 (시안 A {budget_total//2:,}원 / 시안 B {budget_total//2:,}원)",
            "evidence_docs": rag_ctx["evidence_ids"],
            "reasoning_path": reasoning_path,
            "core_message": core_message
        },
        "variants": variants,
        "mode": source_tag,
        "token_usage": token_info
    }


def regenerate_single_variant(
    bundle: Dict,
    target_key: str,
    feedback_reason: str = "",
    use_real_image_api: bool = False
) -> Dict:
    if "variant_rounds" not in bundle:
        bundle["variant_rounds"] = {"A": bundle.get("round_num", 1), "B": bundle.get("round_num", 1)}

    next_v = bundle["variant_rounds"][target_key] + 1
    bundle["variant_rounds"][target_key] = next_v

    old_var = bundle["variants"][target_key]
    concept = old_var.get("raw_concept", old_var["concept_name"])
    version_tag = f"r{next_v}_{int(time.time()) % 10000}"

    sys_prompt = (
        "숙박 광고 시안 1개를 새롭게 개선해서 JSON만 출력해. 느낌표 0개, 이모지 최대 1개, 제목 40자 이내, 본문 125자 이내, "
        "'해오름 스테이' 필수, 강점 키워드(해돋이/오션뷰/침구/깨끗/조용/조식) 1개 이상 필수, 할인/최고/수영장/바비큐 등 금지어 금지.\n"
        '출력: {"concept":"...","headline":"...","body":"...","image_prompt":"..."}'
    )
    usr_prompt = f"기존 컨셉: {concept}\n기존 제목: {old_var['headline']}\n수정 요청: {feedback_reason or '더 감성적이고 담백한 새로운 표현으로 변형'}"
    res, api_status = _call_llm_json(sys_prompt, usr_prompt, max_tokens=320)

    if res:
        new_concept = res.get("concept", concept)
        new_head = res.get("headline", old_var["headline"]).strip()
        new_body = res.get("body", old_var["body"]).strip()
        new_prompt = _ensure_valid_image_prompt(res.get("image_prompt", old_var["image_prompt"]), new_concept)
        src_label = f"단독 LLM 재생성 ({api_status})"
    else:
        new_concept = concept
        new_head = "해오름 스테이의 조용한 평일 아침"
        new_body = "해오름 스테이 오션뷰 창가에서 따뜻한 조식과 함께 둘만의 겨울 여행을 시작해요."
        new_prompt = old_var["image_prompt"]
        src_label = f"로컬 단독 재생성 ({api_status})"

    if use_real_image_api:
        api_img, img_status = _generate_image_via_openai(new_prompt, target_key, version_tag)
        if api_img:
            img_path = api_img
            img_src = f"OpenAI {img_status} (low)"
        else:
            img_path = _generate_fallback_placeholder_image(target_key, new_concept, version_tag)
            img_src = f"로컬 4:5 대체 ({img_status})"
    else:
        img_path = _generate_fallback_placeholder_image(target_key, new_concept, version_tag)
        img_src = "로컬 4:5 프리뷰 (이미지 API 절약 모드)"

    new_var = {
        "variant_id": target_key,
        "concept_name": f"시안 {target_key}: {new_concept} (v{next_v})",
        "raw_concept": new_concept,
        "headline": new_head,
        "body": new_body,
        "image_prompt": new_prompt,
        "image_width": 1440,
        "image_height": 1800,
        "image_path": img_path,
        "copy_source": src_label,
        "image_source": img_src,
        "attempt_logs": [f"단독 재생성 완료 ({src_label})"]
    }
    new_var["validation"] = val.validate_variant(new_var)
    bundle["variants"][target_key] = new_var
    return bundle