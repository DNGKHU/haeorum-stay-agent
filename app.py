import os
import html
import math
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import knowledge_store as ks
import graph_rag as grag
import generator as gen
import validators as val
import meta_publisher as pub
import analysis as ana

st.set_page_config(
    page_title="해오름 스테이 마케팅 AI 에이전트",
    page_icon="🌅",
    layout="wide"
)

ks.ensure_db()

# 사이드바: 사용자별 API 키 직접 입력 (BYOK)
with st.sidebar:
    st.header("🔑 API 키 설정 (선택)")
    st.caption("입력한 키는 현재 브라우저 세션에만 임시 적용되며 서버에 저장되지 않습니다.")

    user_openai_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        placeholder="sk-proj-..."
    )
    if user_openai_key.strip():
        os.environ["OPENAI_API_KEY"] = user_openai_key.strip()

    with st.expander("📱 Meta 광고 연동 키 (4단계 실제 등록용)"):
        user_meta_token = st.text_input(
            "META_ACCESS_TOKEN",
            value=os.getenv("META_ACCESS_TOKEN", ""),
            type="password"
        )
        user_meta_account = st.text_input(
            "META_AD_ACCOUNT_ID",
            value=os.getenv("META_AD_ACCOUNT_ID", ""),
            placeholder="act_123456789"
        )
        user_meta_page = st.text_input(
            "META_PAGE_ID",
            value=os.getenv("META_PAGE_ID", ""),
            placeholder="123456789"
        )
        if user_meta_token.strip():
            os.environ["META_ACCESS_TOKEN"] = user_meta_token.strip()
        if user_meta_account.strip():
            os.environ["META_AD_ACCOUNT_ID"] = user_meta_account.strip()
        if user_meta_page.strip():
            os.environ["META_PAGE_ID"] = user_meta_page.strip()

    if os.getenv("OPENAI_API_KEY", "").strip():
        st.success("✅ OpenAI API 키 연결됨")
    else:
        st.info("ℹ️ 키 미입력 상태 (로컬 규칙 엔진 & 4:5 프리뷰로 동작)")

# 세션 상태 초기화
if "campaign_bundle" not in st.session_state:
    st.session_state["campaign_bundle"] = None
if "approved_variants" not in st.session_state:
    st.session_state["approved_variants"] = {"A": False, "B": False}
if "gen_round" not in st.session_state:
    st.session_state["gen_round"] = 0
if "last_params" not in st.session_state:
    st.session_state["last_params"] = {
        "campaign_goal": "12월 겨울 평일 객실 가동률 50% -> 65% 달성",
        "target_audience": "20 ~ 30대 커플 (겨울 제주 평일 여행객)",
        "budget_total": 500000,
        "simulate_violation_once": False,
        "use_real_image_api": False
    }
if "meta_publish_result" not in st.session_state:
    st.session_state["meta_publish_result"] = None
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "second_plan" not in st.session_state:
    st.session_state["second_plan"] = None


def render_knowledge_graph_visual(triples: list):
    """외부 패키지 없이 순수 SVG 벡터 그래픽으로 노드-화살표 네트워크 그래프 렌더링"""
    if not triples:
        st.info("시각화할 관계 트리플이 없습니다.")
        return

    node_types = {}
    edges = []
    for t in triples[:22]:
        subj = str(t["subject"]).strip()
        obj = str(t["object"]).strip()
        rel = str(t["relation"]).strip()
        ntype = t.get("node_type", "strength")

        node_types.setdefault(subj, "target")
        if ntype == "performance_win":
            node_types[subj] = "campaign"
            node_types[obj] = "win"
        elif ntype == "performance_loss":
            node_types[subj] = "campaign"
            node_types[obj] = "loss"
        elif ntype in {"complaint_uncontrollable", "policy"}:
            node_types[obj] = "excluded"
        else:
            node_types[obj] = "strength"

        edges.append((subj, obj, rel, ntype))

    nodes = list(node_types.keys())
    n = len(nodes)
    if n == 0:
        return

    color_palette = {
        "strength": "#3B82F6",   # 파랑: 핵심 강점 노드
        "win": "#10B981",        # 초록: 성과 승리 전략
        "loss": "#F59E0B",       # 주황: 성과 열세 전략
        "excluded": "#EF4444",   # 빨강: 광고 제외(통제불가 불만/금지 정책)
        "campaign": "#8B5CF6",   # 보라: 캠페인 노드
        "target": "#64748B"      # 슬레이트: 타깃/문서 노드
    }

    width, height = 860, 520
    cx, cy = width / 2, height / 2 + 12
    rx, ry = 310, 185

    pos = {}
    for idx, node in enumerate(nodes):
        angle = (2 * math.pi * idx / n) - (math.pi / 2)
        pos[node] = (cx + rx * math.cos(angle), cy + ry * math.sin(angle))

    svg_parts = [
        '<div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:10px;">',
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Apple SD Gothic Neo\', \'Malgun Gothic\', sans-serif;">',
        '<defs>',
        '<marker id="arrow-gray" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#94A3B8"/></marker>',
        '<marker id="arrow-red" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#EF4444"/></marker>',
        '<marker id="arrow-green" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#10B981"/></marker>',
        '</defs>'
    ]

    legends = [
        ("#3B82F6", "강점 노드"),
        ("#10B981", "성과 승리"),
        ("#EF4444", "광고 제외(불만/금지)"),
        ("#64748B", "타깃/원문"),
        ("#8B5CF6", "캠페인")
    ]
    lx = 24
    for l_color, l_text in legends:
        svg_parts.append(f'<circle cx="{lx}" cy="22" r="6" fill="{l_color}"/>')
        svg_parts.append(f'<text x="{lx + 11}" y="26" font-size="12" fill="#334155" font-weight="600">{html.escape(l_text)}</text>')
        lx += 130

    for idx, (u, v, rel, ntype) in enumerate(edges):
        if u not in pos or v not in pos or u == v:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1.0
        bend = 26 if (idx % 2 == 0) else -26
        ctrl_x = mx - (dy / dist) * bend
        ctrl_y = my + (dx / dist) * bend

        if ntype in {"complaint_uncontrollable", "policy"}:
            stroke_c, marker_id = "#EF4444", "arrow-red"
        elif ntype == "performance_win":
            stroke_c, marker_id = "#10B981", "arrow-green"
        else:
            stroke_c, marker_id = "#94A3B8", "arrow-gray"

        svg_parts.append(
            f'<path d="M {x1:.1f} {y1:.1f} Q {ctrl_x:.1f} {ctrl_y:.1f} {x2:.1f} {y2:.1f}" '
            f'fill="none" stroke="{stroke_c}" stroke-width="1.6" stroke-opacity="0.85" marker-end="url(#{marker_id})"/>'
        )

        lx_pos = 0.25 * x1 + 0.5 * ctrl_x + 0.25 * x2
        ly_pos = 0.25 * y1 + 0.5 * ctrl_y + 0.25 * y2
        short_rel = rel if len(rel) <= 13 else rel[:12] + "…"
        box_w = max(54, len(short_rel) * 9 + 14)
        svg_parts.append(
            f'<rect x="{lx_pos - box_w/2:.1f}" y="{ly_pos - 10:.1f}" width="{box_w}" height="20" '
            f'rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>'
        )
        svg_parts.append(
            f'<text x="{lx_pos:.1f}" y="{ly_pos + 4:.1f}" font-size="10.5" fill="#1E293B" '
            f'text-anchor="middle">{html.escape(short_rel)}</text>'
        )

    for node, (x, y) in pos.items():
        fill_c = color_palette.get(node_types[node], "#64748B")
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="34" fill="{fill_c}" stroke="#FFFFFF" stroke-width="2.5"/>'
        )
        if len(node) <= 7:
            svg_parts.append(
                f'<text x="{x:.1f}" y="{y + 4:.1f}" font-size="11.5" font-weight="700" '
                f'fill="#FFFFFF" text-anchor="middle">{html.escape(node)}</text>'
            )
        else:
            line1 = node[:7]
            line2 = node[7:14] + ("…" if len(node) > 14 else "")
            svg_parts.append(
                f'<text x="{x:.1f}" y="{y - 3:.1f}" font-size="10.5" font-weight="700" '
                f'fill="#FFFFFF" text-anchor="middle">{html.escape(line1)}</text>'
            )
            svg_parts.append(
                f'<text x="{x:.1f}" y="{y + 11:.1f}" font-size="10.5" font-weight="700" '
                f'fill="#FFFFFF" text-anchor="middle">{html.escape(line2)}</text>'
            )

    svg_parts.append("</svg></div>")
    components.html("".join(svg_parts), height=555)


def trigger_generation_all(increment_round: bool = True):
    if increment_round or st.session_state["gen_round"] == 0:
        st.session_state["gen_round"] += 1

    r_num = st.session_state["gen_round"]
    params = st.session_state["last_params"]

    bundle = gen.run_first_planning_and_generation(
        campaign_goal=params["campaign_goal"],
        target_audience=params["target_audience"],
        budget_total=params["budget_total"],
        simulate_violation_once=params["simulate_violation_once"],
        round_num=r_num,
        use_real_image_api=params["use_real_image_api"]
    )
    st.session_state["campaign_bundle"] = bundle
    st.session_state["approved_variants"] = {"A": False, "B": False}
    st.session_state["meta_publish_result"] = None

    for k in ["A", "B"]:
        st.session_state[f"edit_head_{k}"] = bundle["variants"][k]["headline"]
        st.session_state[f"edit_body_{k}"] = bundle["variants"][k]["body"]


def trigger_regenerate_one(target_key: str, feedback_reason: str = ""):
    bundle = st.session_state.get("campaign_bundle")
    if not bundle:
        return
    updated_bundle = gen.regenerate_single_variant(
        bundle=bundle,
        target_key=target_key,
        feedback_reason=feedback_reason,
        use_real_image_api=st.session_state["last_params"]["use_real_image_api"]
    )
    st.session_state["campaign_bundle"] = updated_bundle
    st.session_state["approved_variants"][target_key] = False
    st.session_state["meta_publish_result"] = None

    st.session_state[f"edit_head_{target_key}"] = updated_bundle["variants"][target_key]["headline"]
    st.session_state[f"edit_body_{target_key}"] = updated_bundle["variants"][target_key]["body"]


def render_instagram_feed_preview(variant: dict, landing_url: str):
    with st.container(border=True):
        p_col1, p_col2 = st.columns([4, 1])
        with p_col1:
            st.markdown("🌅 **haeorum_stay_jeju**  \n<sub>Sponsored · 제주 서귀포 해오름 스테이</sub>", unsafe_allow_html=True)
        with p_col2:
            st.markdown("<div style='text-align:right; color:#888; font-size:18px;'>•••</div>", unsafe_allow_html=True)

        st.image(variant["image_path"], use_container_width=True)

        st.markdown(
            f"""
            <div style="background-color:#f0f2f5; padding:10px 14px; border-radius:6px;
                        display:flex; justify-content:space-between; align-items:center; margin-top:-6px; margin-bottom:10px;">
                <span style="font-size:12px; color:#555;">{landing_url}</span>
                <span style="background-color:#0095f6; color:white; font-weight:600;
                             font-size:13px; padding:5px 14px; border-radius:6px;">예약하기 &gt;</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("♡ &nbsp; 💬 &nbsp; ➢ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 🔖")
        st.markdown(f"**{variant['headline']}**")
        st.markdown(f"**haeorum_stay_jeju** {variant['body']}")
        st.caption(f"{variant['concept_name']} · 등록 상태: PAUSED")


st.title("🌅 해오름 스테이 마케팅 AI 에이전트")
st.caption("초저비용 동적 Graph RAG · 실제 데이터 기반 추론 및 Meta PAUSED 등록 파이프라인")

tabs = st.tabs([
    "① 비정형 데이터 및 동적 그래프 RAG",
    "② 그래프 추론 기획 및 시안 생성",
    "③ 규칙 검수 및 인간 승인",
    "④ 메타 광고 등록 (PAUSED)",
    "⑤ 광고 성과 분석 및 2차 기획"
])

# ==============================================================================
# TAB 1: 비정형 데이터 수집 및 동적 지식 그래프 RAG 구축
# ==============================================================================
with tabs[0]:
    st.subheader("1단계: 비정형 데이터 수집 및 LLM 증분 지식 그래프 구축")
    st.markdown(
        "새로운 리뷰나 메모를 넣으면 **증분 캐싱**을 통해 신규 문서만 초경량 LLM으로 분석하여 "
        "**엔티티-관계 트리플**을 동적으로 추출합니다."
    )

    col_input, col_view = st.columns([1, 1.55], gap="large")

    with col_input:
        st.markdown("#### 📥 비정형 데이터 입력")
        input_mode = st.radio(
            "입력 방식 선택",
            ["직접 텍스트 입력", "TXT 파일 일괄 업로드"],
            horizontal=True
        )

        if input_mode == "직접 텍스트 입력":
            with st.form("single_input_form", clear_on_submit=True):
                raw_input = st.text_area(
                    "리뷰, 고객 쪽지, 또는 사장님 메모를 입력하세요",
                    height=140,
                    placeholder="예시: 밤에 루프탑에서 별이 쏟아질 듯 보여서 여자친구가 정말 감동했어요!"
                )
                submitted = st.form_submit_button("⚡ 즉시 분류 및 그래프 추출", use_container_width=True)

                if submitted and raw_input.strip():
                    saved = ks.add_document(raw_input)
                    st.success(f"적재 완료! [{saved['id']}] {saved['category']} -> 그래프 업데이트됨")
        else:
            uploaded_txt = st.file_uploader("줄 단위로 구분된 .txt 파일을 업로드하세요", type=["txt"])
            if uploaded_txt is not None and st.button("📂 파일 일괄 그래프 적재", use_container_width=True):
                content = uploaded_txt.read().decode("utf-8")
                added_list = ks.add_bulk_from_txt(content)
                st.success(f"총 {len(added_list)}건이 지식 그래프에 반영되었습니다.")

        st.divider()
        with st.expander("🛠️ 전체 데이터 및 그래프 완전 초기화"):
            if st.button("원문 샘플(4건) 및 그래프 캐시 전체 리셋", use_container_width=True):
                ks.reset_to_default()
                grag.clear_performance_graph()
                grag.clear_triple_cache()
                st.session_state["campaign_bundle"] = None
                st.session_state["analysis_result"] = None
                st.session_state["second_plan"] = None
                st.session_state["gen_round"] = 0
                st.rerun()

    with col_view:
        records = ks.load_all()
        kg = grag.build_knowledge_graph()

        # 상단 제목 + 원문 기반 NTT 관계 트리플 재구성 버튼
        gh_col1, gh_col2 = st.columns([2.2, 1])
        with gh_col1:
            st.markdown(f"#### 🕸️ 실시간 지식 그래프 상태 (원문 {len(records)}건 / 관계 {len(kg['triples'])}개)")
        with gh_col2:
            if st.button(
                "🔄 원문 기반 NTT 트리플 재구성",
                key="rebuild_ntt_triples",
                use_container_width=True,
                help="현재 원문 문서 저장소의 모든 문서를 기준으로 기존 추출 캐시를 비우고 엔티티-관계(NTT) 트리플을 처음부터 다시 추출합니다."
            ):
                grag.clear_triple_cache()
                st.toast("원문 문서 저장소를 기준으로 NTT 관계 트리플을 재구성합니다.")
                st.rerun()

        api_stat = kg.get("api_status", "")
        if "LLM 동적 추출" in api_stat or "정상 연결" in api_stat or "캐시 연결됨" in api_stat:
            st.success(f"🤖 **그래프 추출 엔진:** {api_stat}")
        else:
            st.warning(f"⚠️ **그래프 추출 엔진:** {api_stat} (로컬 규칙 추출로 대체 동작 중)")

        m1, m2, m3 = st.columns(3)
        m1.metric("추출된 그래프 관계", f"{len(kg['triples'])}개")
        m2.metric("도출된 강점 노드", f"{len(kg['ranked_strengths'])}종")
        m3.metric("신규 추출 토큰", f"{kg['new_tokens_used']} tok")

        show_graph_viz = st.toggle("🕸️ 시각적 네트워크 그래프(노드-화살표 그림) 보기", value=False)
        if show_graph_viz:
            render_knowledge_graph_visual(kg["triples"])

        if kg["ranked_strengths"]:
            st.markdown("**📊 그래프 강점 노드 연결 빈도 (동적 집계)**")
            st.dataframe(pd.DataFrame(kg["ranked_strengths"]), use_container_width=True, hide_index=True)

        with st.expander("🔗 추출된 엔티티-관계 트리플(Graph Triples) 전체 보기", expanded=True):
            if kg["triples"]:
                st.dataframe(pd.DataFrame(kg["triples"]), use_container_width=True, hide_index=True, height=210)
            else:
                st.info("추출된 관계 트리플이 없습니다. 좌측에서 텍스트를 입력해 주세요.")

        st.markdown("**📚 원문 문서 저장소 (다중 선택 삭제)**")
        display_rows = [
            {
                "선택": False,
                "ID": r["id"],
                "카테고리": r["category"],
                "한 줄 요약": r["summary"],
            }
            for r in records
        ]
        edited_df = st.data_editor(
            pd.DataFrame(display_rows),
            column_config={
                "선택": st.column_config.CheckboxColumn("선택", default=False),
                "ID": st.column_config.TextColumn("ID", disabled=True),
                "카테고리": st.column_config.TextColumn("카테고리", disabled=True),
                "한 줄 요약": st.column_config.TextColumn("한 줄 요약", disabled=True),
            },
            use_container_width=True,
            hide_index=True,
            key="knowledge_table_editor"
        )
        selected_ids = edited_df[edited_df["선택"] == True]["ID"].tolist()
        if st.button(f"🗑️ 선택 항목 삭제 ({len(selected_ids)}건)", disabled=len(selected_ids) == 0):
            ks.delete_documents(selected_ids)
            st.rerun()

# ==============================================================================
# TAB 2: 그래프 추론 기획 및 시안 생성 (1차/2차 전환 및 초기화 지원)
# ==============================================================================
with tabs[1]:
    st.subheader("2단계: 실제 그래프 근거 기반 동적 기획 및 시안 A/B 생성")
    col_cfg, col_out = st.columns([1, 1.5], gap="large")

    with col_cfg:
        past_perf = grag.load_performance_from_graph()
        with st.container(border=True):
            st.markdown("#### 🧭 현재 기획 라운드 상태")
            if past_perf:
                st.warning(
                    f"현재 그래프에 **직전 성과 학습 기록(승리: {past_perf['winner_concept']})**이 저장되어 있어 "
                    "**2차 기획 모드**로 동작 중입니다."
                )
                if st.button("🔄 성과 기록 지우고 1차 기획으로 초기화", use_container_width=True):
                    grag.clear_performance_graph()
                    st.session_state["campaign_bundle"] = None
                    st.session_state["analysis_result"] = None
                    st.session_state["second_plan"] = None
                    st.session_state["approved_variants"] = {"A": False, "B": False}
                    st.session_state["gen_round"] = 0
                    st.toast("성과 학습 기록이 초기화되었습니다. 이제 1차 기획부터 시작할 수 있습니다.")
                    st.rerun()
            else:
                st.success("현재 **1차 초기 기획 모드**입니다. (1단계 지식 그래프의 리뷰·메모 근거만 사용)")

        st.markdown("#### ⚙️ 캠페인 조건 및 비용 옵션")
        campaign_goal = st.text_input("캠페인 목표", value=st.session_state["last_params"]["campaign_goal"])
        target_audience = st.text_input("핵심 타깃", value=st.session_state["last_params"]["target_audience"])
        budget_total = st.number_input(
            "월 총 광고 예산 (원)",
            min_value=100000,
            max_value=5000000,
            value=st.session_state["last_params"]["budget_total"],
            step=50000
        )

        use_real_image_api = st.checkbox(
            "🎨 실제 OpenAI 이미지 API 호출하기 (체크 해제 시 $0 프리뷰)",
            value=st.session_state["last_params"]["use_real_image_api"],
            help="평소 테스트 시에는 체크를 끄면 이미지 API 비용이 0원이며, 최종 시안 생성 시에만 켜시면 됩니다."
        )
        simulate_violation = st.checkbox(
            "🧪 금지어 위반 및 자동 재작성 루프 테스트",
            value=st.session_state["last_params"]["simulate_violation_once"]
        )

        st.session_state["last_params"] = {
            "campaign_goal": campaign_goal,
            "target_audience": target_audience,
            "budget_total": budget_total,
            "simulate_violation_once": simulate_violation,
            "use_real_image_api": use_real_image_api
        }

        btn_label = "🔁 [2차 기획] 실제 성과 반영 시안 A/B 생성" if past_perf else "🚀 [1차 기획] 그래프 근거 시안 A/B 생성"

        if st.button(btn_label, type="primary", use_container_width=True):
            with st.spinner("지식 그래프 탐색 및 LLM 기획·카피 동적 추론 중..."):
                trigger_generation_all(increment_round=True)
                st.success("동적 기획안과 시안 A/B 생성이 완료되었습니다!")
                st.rerun()

    with col_out:
        bundle = st.session_state.get("campaign_bundle")
        if bundle:
            u = bundle.get("token_usage", {})
            tok_str = f" | 토큰: 입력 {u.get('prompt_tokens', 0)} / 출력 {u.get('completion_tokens', 0)}" if u else ""
            head_col1, head_col2 = st.columns([2.3, 1])
            with head_col1:
                st.info(f"**{bundle['plan']['round_label']}** | {bundle['mode']}{tok_str}")
            with head_col2:
                if st.button("🔄 둘 다 새로 만들기", key="regen_all_tab2", use_container_width=True):
                    trigger_generation_all(increment_round=True)
                    st.rerun()

            plan = bundle["plan"]
            st.markdown("#### 📋 도출된 캠페인 기획서")
            st.write(f"**전략 요약:** {plan['strategy_summary']}")
            st.write(f"**핵심 메시지:** {plan['core_message']}")
            st.write(f"**인용된 근거 노드/문서:** `{', '.join(plan['evidence_docs'])}`")

            with st.expander("🧭 AI 추론 경로(Reasoning Path) 확인", expanded=True):
                for step_txt in plan.get("reasoning_path", []):
                    st.write(f"• {step_txt}")

            st.divider()
            for k in ["A", "B"]:
                v = bundle["variants"][k]
                with st.container(border=True):
                    c_title, c_btn = st.columns([2.5, 1])
                    with c_title:
                        st.markdown(f"**{v['concept_name']}**")
                    with c_btn:
                        if st.button(f"🔄 시안 {k}만 다시 생성", key=f"regen_one_tab2_{k}", use_container_width=True):
                            trigger_regenerate_one(k)
                            st.rerun()

                    st.write(f"- **제목 ({len(v['headline'])}/40자):** {v['headline']}")
                    st.write(f"- **본문 ({len(v['body'])}/125자):** {v['body']}")
                    for log in v["attempt_logs"]:
                        if "탈락" in log:
                            st.warning(f"🔄 {log}")
                        else:
                            st.success(f"✅ {log}")
        else:
            st.info("좌측에서 **[1차 기획] 그래프 근거 시안 A/B 생성** 버튼을 눌러 시작해 주세요.")

# ==============================================================================
# TAB 3: Python 규칙 검수 및 인간 최종 승인
# ==============================================================================
with tabs[2]:
    st.subheader("3단계: Python 규칙 검수 및 담당자 문구 다듬기 · 최종 컨펌")
    bundle = st.session_state.get("campaign_bundle")
    if not bundle:
        st.warning("먼저 **[② 그래프 추론 기획 및 시안 생성]** 탭에서 시안을 생성해 주세요.")
    else:
        col_a, col_b = st.columns(2, gap="large")
        for key, col in [("A", col_a), ("B", col_b)]:
            var = bundle["variants"][key]
            is_approved = st.session_state["approved_variants"][key]

            with col:
                with st.container(border=True):
                    head_l, head_r = st.columns([2, 1])
                    with head_l:
                        st.markdown(f"### {var['concept_name']}")
                    with head_r:
                        if st.button(f"🔄 시안 {key}만 다시 만들기", key=f"regen_one_tab3_{key}", disabled=is_approved, use_container_width=True):
                            reason = st.session_state.get(f"regen_reason_{key}", "")
                            trigger_regenerate_one(key, feedback_reason=reason)
                            st.rerun()

                    st.image(var["image_path"], caption=f"시안 {key} ({var['image_source']})", use_container_width=True)

                    if not is_approved:
                        st.text_input(
                            f"시안 {key} 다시 만들기 요청 사유 (선택)",
                            placeholder="예: 루프탑 별보기 감성을 조금 더 강조해 주세요",
                            key=f"regen_reason_{key}"
                        )

                    edited_headline = st.text_input("광고 제목 (40자 이내, 느낌표 금지)", value=var["headline"], disabled=is_approved, key=f"edit_head_{key}")
                    edited_body = st.text_area("광고 본문 (125자 이내, '해오름 스테이' 필수)", value=var["body"], height=105, disabled=is_approved, key=f"edit_body_{key}")

                    var["headline"] = edited_headline
                    var["body"] = edited_body
                    live_check = val.validate_variant(var)

                    c_info = live_check["copy_check"]
                    i_info = live_check["image_check"]
                    st.write(
                        f"- 제목: `{c_info['headline_len']}/40자` | 본문: `{c_info['body_len']}/125자` | "
                        f"이모지: `{c_info['emoji_count']}/1개` | 규격: `{i_info['resolution']} ({i_info['ratio']})`"
                    )

                    if live_check["passed"]:
                        st.success("✅ Python 규칙 검수 통과")
                    else:
                        for err in live_check["errors"]:
                            st.error(f"❌ 검수 실패: {err}")

                    if is_approved:
                        st.success(f"🎉 시안 {key} 최종 컨펌 완료")
                        if st.button(f"↩️ 시안 {key} 컨펌 취소", key=f"unapprove_{key}", use_container_width=True):
                            st.session_state["approved_variants"][key] = False
                            st.rerun()
                    else:
                        if st.button(f"✅ 시안 {key} 최종 컨펌", key=f"approve_{key}", type="primary", disabled=not live_check["passed"], use_container_width=True):
                            st.session_state["approved_variants"][key] = True
                            st.rerun()

# ==============================================================================
# TAB 4: 메타 광고 계정 실제 등록 (PAUSED) + 인스타그램 피드 미리보기 UI
# ==============================================================================
with tabs[3]:
    st.subheader("4단계: Meta Marketing API 실제 광고 등록 (PAUSED) 및 피드 미리보기")
    bundle = st.session_state.get("campaign_bundle")
    approved_map = st.session_state["approved_variants"]
    approved_keys = [k for k in ["A", "B"] if approved_map.get(k, False)]

    if not bundle or len(approved_keys) == 0:
        st.warning("⚠️ 먼저 **[③ 규칙 검수 및 인간 승인]** 탭에서 최소 1개 이상의 시안을 최종 컨펌해 주세요.")
    else:
        st.success(f"✅ 등록 대상 확정 시안: **{', '.join([f'시안 {k}' for k in approved_keys])}** (안전 상태: **PAUSED** 고정)")

        with st.container(border=True):
            landing_url = st.text_input("광고 클릭 시 이동할 연결 URL", value="https://booking.naver.com", key="meta_landing_url")
            if st.button(f"🚀 Meta 광고 계정에 PAUSED 상태로 실제 등록 실행 ({len(approved_keys)}개 시안)", type="primary", use_container_width=True):
                with st.spinner("Meta Marketing API 서버 통신 중..."):
                    try:
                        publisher = pub.MetaPausedPublisher()
                        result = publisher.publish_approved_variants(bundle=bundle, approved_keys=approved_keys, landing_url=landing_url)
                        st.session_state["meta_publish_result"] = result
                        st.success(f"🎉 Meta 광고 등록 완료! 캠페인 ID: `{result['campaign_id']}` (상태: PAUSED)")
                    except pub.MetaApiError as api_err:
                        st.error(f"❌ Meta API 오류 발생 ({api_err.step})")
                        st.code(str(api_err), language="text")
                    except Exception as e:
                        st.error(f"❌ 실행 오류: {e}")

            if st.session_state.get("meta_publish_result"):
                res = st.session_state["meta_publish_result"]
                st.info(f"**등록 완료 리포트** | 캠페인 ID: `{res['campaign_id']}` | 상태: **`{res['status']}`**")
                st.dataframe(pd.DataFrame(res["ads"]), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 📱 인스타그램 피드 광고 실제 노출 미리보기")
        if len(approved_keys) == 2:
            ig_col1, ig_col2 = st.columns(2, gap="large")
            with ig_col1:
                render_instagram_feed_preview(bundle["variants"]["A"], landing_url)
            with ig_col2:
                render_instagram_feed_preview(bundle["variants"]["B"], landing_url)
        else:
            _, ig_center_m, _ = st.columns([1, 2, 1])
            with ig_center_m:
                render_instagram_feed_preview(bundle["variants"][approved_keys[0]], landing_url)

# ==============================================================================
# TAB 5: 광고 성과 분석 및 2차 기획 자동 전환
# ==============================================================================
with tabs[4]:
    st.subheader("5단계: 광고 성과 CSV 분석 및 2차 캠페인 기획 자동 전환")
    col_csv_in, col_csv_out = st.columns([1, 1.6], gap="large")

    with col_csv_in:
        st.markdown("#### 📊 성과 데이터 입력")
        perf_source = st.radio(
            "성과 CSV 선택",
            ["기획서 표준 성과 CSV 불러오기 (12월 5주간)", "성과 CSV 파일 직접 업로드"],
            horizontal=False
        )
        target_df = ana.get_default_csv_df() if perf_source == "기획서 표준 성과 CSV 불러오기 (12월 5주간)" else None
        if perf_source == "성과 CSV 파일 직접 업로드":
            uploaded_csv = st.file_uploader("성과 CSV 파일 업로드", type=["csv"])
            if uploaded_csv is not None:
                target_df = pd.read_csv(uploaded_csv, encoding='utf-8-sig')

        existing_rooms = st.number_input("기존 예약 객실 수 (실)", value=57, min_value=0)
        total_rooms = st.number_input("전체 평일 가용 객실 수 (실)", value=115, min_value=1)

        if target_df is not None:
            if st.button("📈 성과 정밀 분석 및 지식 그래프 학습 반영", type="primary", use_container_width=True):
                bundle = st.session_state.get("campaign_bundle")
                current_concepts = (
                    {
                        "A": bundle["variants"]["A"].get("raw_concept", "시안 A"),
                        "B": bundle["variants"]["B"].get("raw_concept", "시안 B")
                    }
                    if bundle else None
                )
                res = ana.analyze_campaign_performance(
                    target_df,
                    existing_booked_rooms=existing_rooms,
                    total_weekday_rooms=total_rooms,
                    variant_concepts=current_concepts
                )
                sec_plan = ana.generate_second_round_plan(res)
                st.session_state["analysis_result"] = res
                st.session_state["second_plan"] = sec_plan

                ks.add_document(sec_plan["learning_note"])
                grag.save_performance_to_graph(res, sec_plan)
                st.success("분석 완료! 실제 승리 시안의 컨셉과 수치가 지식 그래프에 저장되었습니다.")

    with col_csv_out:
        res = st.session_state.get("analysis_result")
        sec_plan = st.session_state.get("second_plan")

        if res and sec_plan:
            var_a = res["variants"]["A"]
            var_b = res["variants"]["B"]
            win_k = res["winner"]
            win_v = res["variants"][win_k]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("시안 A CTR", f"{var_a['CTR(%)']}%", f"예약 {var_a['예약(건)']}건")
            c2.metric("시안 B CTR", f"{var_b['CTR(%)']}%", f"예약 {var_b['예약(건)']}건")
            c3.metric(f"승리 시안({win_k}) CPA", f"{win_v['예약당비용(원)']:,}원")
            c4.metric(
                "최종 평일 가동률",
                f"{res['occupancy_pct']}% ({res['final_booked_rooms']}/{res['total_weekday_rooms']}실)",
                f"목표 65% 대비 {res['shortfall_rooms']}건 부족",
                delta_color="inverse"
            )

            st.dataframe(pd.DataFrame([var_a, var_b]), use_container_width=True, hide_index=True)
            pivot_ctr = res["raw_df"].pivot(index="주차", columns="시안", values="계산_CTR(%)")
            st.line_chart(pivot_ctr, height=200)

            st.divider()
            st.success(f"**지식 그래프에 저장된 학습 결과:** {sec_plan['learning_note']}")
            st.info(f"**2차 기획 전환 지침:** {sec_plan['shifted_core_message']}")
            for step in sec_plan["next_action_plan"]:
                st.write(f"- {step}")
            st.caption("👉 이제 **[② 그래프 추론 기획 및 시안 생성]** 탭으로 돌아가 **[2차 기획]**을 누르면 실제 승리 컨셉을 바탕으로 완전히 새로운 A/B 시안이 생성됩니다!")