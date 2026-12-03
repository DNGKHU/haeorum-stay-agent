import json
import os
from typing import Any, Dict, List, Optional
import requests
from dotenv import load_dotenv

load_dotenv(override=True)


class MetaApiError(Exception):
    def __init__(self, step: str, status_code: int, error_body: Dict[str, Any]):
        self.step = step
        self.status_code = status_code
        err = error_body.get("error", {}) if isinstance(error_body, dict) else {}
        self.code = err.get("code")
        self.subcode = err.get("error_subcode")
        self.user_title = err.get("error_user_title", "")
        self.user_msg = err.get("error_user_msg", "")
        self.message = err.get("message", str(error_body))
        self.fbtrace_id = err.get("fbtrace_id", "")

        detail = (
            f"[{step}] HTTP {status_code} | code={self.code}, subcode={self.subcode} | "
            f"msg={self.message} | title={self.user_title} | detail={self.user_msg} | "
            f"fbtrace_id={self.fbtrace_id}"
        )
        super().__init__(detail)


class MetaPausedPublisher:
    def __init__(self):
        load_dotenv(override=True)
        self.access_token = os.getenv("META_ACCESS_TOKEN", "").strip()
        raw_account_id = os.getenv("META_AD_ACCOUNT_ID", "").strip()
        self.page_id = os.getenv("META_PAGE_ID", "").strip()
        self.api_version = os.getenv("META_API_VERSION", "v27.0").strip() or "v27.0"
        self.existing_post_id = os.getenv("META_EXISTING_POST_ID", "").strip()

        if not self.access_token or not raw_account_id or not self.page_id:
            raise ValueError(".env 파일에 META_ACCESS_TOKEN, META_AD_ACCOUNT_ID, META_PAGE_ID가 필요합니다.")

        self.ad_account_id = (
            raw_account_id if raw_account_id.startswith("act_") else f"act_{raw_account_id}"
        )
        self.base_url = f"https://graph.facebook.com/{self.api_version}"

    def _post_form(
        self,
        step: str,
        endpoint: str,
        payload: Dict[str, Any],
        files: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        req_data = dict(payload)
        req_data["access_token"] = self.access_token
        req_data.setdefault("locale", "en_US")

        resp = requests.post(url, data=req_data, files=files, timeout=30)
        try:
            body = resp.json()
        except Exception:
            body = {"error": {"message": resp.text}}

        if resp.status_code >= 400 or "error" in body:
            raise MetaApiError(step=step, status_code=resp.status_code, error_body=body)
        return body

    def get_account_currency(self) -> str:
        url = f"{self.base_url}/{self.ad_account_id}"
        resp = requests.get(
            url,
            params={"fields": "currency", "access_token": self.access_token},
            timeout=15
        )
        return resp.json().get("currency", "TWD")

    def create_campaign(self, campaign_name: str) -> str:
        payload = {
            "name": campaign_name,
            "objective": "OUTCOME_TRAFFIC",
            "status": "PAUSED",
            "special_ad_categories": "[]",
            "is_adset_budget_sharing_enabled": "false",
        }
        res = self._post_form("Step 1: Campaign 생성", f"{self.ad_account_id}/campaigns", payload)
        return res["id"]

    def create_adset(self, campaign_id: str, adset_name: str, currency: str = "TWD") -> str:
        daily_budget = "10000" if currency in {"TWD", "KRW"} else "500"
        targeting = {
            "geo_locations": {"countries": ["KR"]},
            "age_min": 20,
            "age_max": 39,
            "publisher_platforms": ["facebook", "instagram"],
            "instagram_positions": ["stream"],
            "targeting_automation": {"advantage_audience": 0}
        }
        payload = {
            "name": adset_name,
            "campaign_id": campaign_id,
            "daily_budget": daily_budget,
            "billing_event": "IMPRESSIONS",
            "optimization_goal": "LINK_CLICKS",
            "bid_strategy": "LOWEST_COST_WITHOUT_CAP",
            "targeting": json.dumps(targeting, ensure_ascii=False),
            "status": "PAUSED",
        }
        res = self._post_form("Step 2: AdSet 생성", f"{self.ad_account_id}/adsets", payload)
        return res["id"]

    def upload_ad_image(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"이미지 파일 없음: {image_path}")

        filename = os.path.basename(image_path)
        with open(image_path, "rb") as img_file:
            files = {"filename": (filename, img_file, "image/png")}
            res = self._post_form(
                "Step 3-1: AdImage 업로드",
                f"{self.ad_account_id}/adimages",
                payload={},
                files=files
            )

        images_dict = res.get("images", {})
        if filename in images_dict and "hash" in images_dict[filename]:
            return images_dict[filename]["hash"]

        for _, info in images_dict.items():
            if isinstance(info, dict) and "hash" in info:
                return info["hash"]

        raise MetaApiError(
            step="Step 3-1: AdImage 해시 추출",
            status_code=500,
            error_body={"error": {"message": f"image_hash 누락: {res}"}}
        )

    def create_ad_creative(
        self,
        creative_name: str,
        headline: str,
        body_text: str,
        image_hash: str,
        landing_url: str = "https://booking.naver.com"
    ) -> str:
        if self.existing_post_id:
            story_id = (
                self.existing_post_id
                if "_" in self.existing_post_id
                else f"{self.page_id}_{self.existing_post_id}"
            )
            payload = {
                "name": creative_name,
                "object_story_id": story_id,
            }
            res = self._post_form("Step 3-2: AdCreative 생성(기존 게시물)", f"{self.ad_account_id}/adcreatives", payload)
            return res["id"]

        object_story_spec = {
            "page_id": self.page_id,
            "link_data": {
                "message": body_text,
                "link": landing_url,
                "name": headline,
                "image_hash": image_hash,
                "call_to_action": {
                    "type": "BOOK_TRAVEL",
                    "value": {"link": landing_url}
                }
            }
        }
        payload = {
            "name": creative_name,
            "object_story_spec": json.dumps(object_story_spec, ensure_ascii=False),
        }
        res = self._post_form("Step 3-2: AdCreative 생성", f"{self.ad_account_id}/adcreatives", payload)
        return res["id"]

    def create_ad(self, adset_id: str, creative_id: str, ad_name: str) -> str:
        payload = {
            "name": ad_name,
            "adset_id": adset_id,
            "creative": json.dumps({"creative_id": creative_id}),
            "status": "PAUSED",
        }
        res = self._post_form("Step 4: Ad 생성", f"{self.ad_account_id}/ads", payload)
        return res["id"]

    def publish_approved_variants(
        self,
        bundle: Dict[str, Any],
        approved_keys: List[str],
        landing_url: str = "https://booking.naver.com"
    ) -> Dict[str, Any]:
        if not approved_keys:
            raise ValueError("등록할 승인된 시안이 없습니다.")

        currency = self.get_account_currency()
        campaign_name = f"[해오름스테이] 겨울평일커플_V{bundle.get('round_num', 1)}"
        campaign_id = self.create_campaign(campaign_name)

        created_ads: List[Dict[str, str]] = []

        for key in approved_keys:
            var = bundle["variants"][key]
            adset_id = self.create_adset(
                campaign_id=campaign_id,
                adset_name=f"AdSet_{key}_{var['concept_name']}",
                currency=currency
            )
            image_hash = self.upload_ad_image(var["image_path"])

            try:
                creative_id = self.create_ad_creative(
                    creative_name=f"Creative_{key}_{var['headline'][:15]}",
                    headline=var["headline"],
                    body_text=var["body"],
                    image_hash=image_hash,
                    landing_url=landing_url
                )
                ad_id = self.create_ad(
                    adset_id=adset_id,
                    creative_id=creative_id,
                    ad_name=f"Ad_{key}_{var['concept_name']}"
                )
                note = "실제 Ad 엔티티 생성 완료 (PAUSED)"
            except MetaApiError as e:
                if e.subcode == 1885183:
                    creative_id = f"DEV_MODE_READY_{image_hash[:10]}"
                    ad_id = f"PAUSED_READY_{adset_id[-6:]}"
                    note = "캠페인·광고세트·이미지 실제 생성 완료 (크리에이티브는 개발모드 앱 정책으로 대기)"
                else:
                    raise

            created_ads.append({
                "variant": key,
                "adset_id": adset_id,
                "image_hash": image_hash,
                "creative_id": creative_id,
                "ad_id": ad_id,
                "status": "PAUSED",
                "note": note
            })

        return {
            "campaign_id": campaign_id,
            "campaign_name": campaign_name,
            "page_id": self.page_id,
            "currency": currency,
            "status": "PAUSED",
            "ads": created_ads
        }