"""
Aliyun Content Safety (Green) TextModerationPlus text compliance filtering.

Filters content that might trip Aliyun's mail-review interception before the push email is sent, so the whole email never fails to send.

Environment variables:
    INBRIEF_ALIYUN_AK              AccessKey ID of the main or sub account
    INBRIEF_ALIYUN_SK              The matching AccessKey Secret
    INBRIEF_GREEN_ENDPOINT         optional, default green-cip.cn-shanghai.aliyuncs.com
    INBRIEF_GREEN_SERVICE          optional, default comment_detection (the standard TextModeration general scenario)

With no configuration or the SDK missing, the function returns safe=True with a warning and never blocks the business.
"""
import json
import logging
import os
from typing import Optional, Tuple

_client = None
_client_init_failed = False


def _get_client():
    global _client, _client_init_failed
    if _client is not None or _client_init_failed:
        return _client

    ak = os.environ.get('INBRIEF_ALIYUN_AK')
    sk = os.environ.get('INBRIEF_ALIYUN_SK')
    if not ak or not sk:
        logging.warning("Compliance filter: INBRIEF_ALIYUN_AK/SK not set, skipping moderation")
        _client_init_failed = True
        return None

    try:
        from alibabacloud_green20220302.client import Client
        from alibabacloud_tea_openapi import models as open_api_models
    except ImportError:
        logging.warning("Compliance filter: alibabacloud_green20220302 SDK not installed, skipping moderation")
        _client_init_failed = True
        return None

    endpoint = os.environ.get('INBRIEF_GREEN_ENDPOINT', 'green-cip.cn-shanghai.aliyuncs.com')
    config = open_api_models.Config(access_key_id=ak, access_key_secret=sk, endpoint=endpoint)
    _client = Client(config)
    return _client


def check_text(text: str) -> Tuple[bool, Optional[str]]:
    """
    Checks whether one piece of text is compliant.

    Returns:
        (safe, labels)
        safe=True means it passed; safe=False means a violation was hit, with labels the hit-label string.
        With the SDK unconfigured / on a call error it returns (True, None) to avoid blocking the business, but logs a warning.
    """
    if not text or not text.strip():
        return True, None

    client = _get_client()
    if client is None:
        return True, None

    try:
        from alibabacloud_green20220302 import models as green_models
        # Switched to the standard TextModeration (text_standard bills 0.00075/call on its own),
        # no longer Plus (Plus additionally triggers text_llm_basic at 0.00125/call, 0.002 per call combined).
        # comment_detection is the standard TextModeration's general-purpose text scenario, covering politics/ads/profanity/abuse/terror and more
        # (nlp_detection exists only in Plus; the standard version errors with service is invalid)
        service = os.environ.get('INBRIEF_GREEN_SERVICE', 'comment_detection')
        # The comment_detection docs cap text at 600 chars; emoji / 4-byte unicode may count as 2, so conservatively slice at 500
        max_len = 500
        chunks = [text[i:i + max_len] for i in range(0, len(text), max_len)] or [text]
        for idx, snippet in enumerate(chunks):
            request = green_models.TextModerationRequest(
                service=service,
                service_parameters=json.dumps({'content': snippet}),
            )
            response = client.text_moderation(request)
            body = response.body
            if body.code != 200:
                logging.warning(
                    f"Compliance filter: API returned code={body.code} msg={body.message} "
                    f"(chunk {idx+1}/{len(chunks)}, chunk_len={len(snippet)})"
                )
                continue
            data = body.data
            # body.data may be a dict or an object depending on SDK version; field extraction is unified
            def _pick(obj, key):
                if obj is None:
                    return None
                if isinstance(obj, dict):
                    return obj.get(key)
                return getattr(obj, key, None)

            labels_str = (_pick(data, 'labels') or '').strip()
            risk_level = (_pick(data, 'riskLevel') or '').strip()
            reason = (_pick(data, 'reason') or '').strip()
            # Aliyun's returned riskLevel is in practice sometimes English (high/medium/low/none)
            # and sometimes Chinese (高风险/中风险/低风险/无风险); both are covered.
            # Only high risk is blocked: medium/low also carry labels and routinely false-positive normal content, so only riskLevel is read and labels are no longer judged.
            rl_lower = risk_level.lower()
            high_risk_values = {'high', '高风险'}
            hit = rl_lower in high_risk_values or risk_level in high_risk_values
            # For debugging: record each call's key fields, for cross-checking against the console
            logging.info(
                f"Compliance filter raw: chunk {idx+1}/{len(chunks)} "
                f"labels={labels_str!r} riskLevel={risk_level!r} reason={reason!r} hit={hit}"
            )
            if hit:
                detail = labels_str or f'riskLevel={risk_level}' or reason
                return False, detail
        return True, None
    except Exception as e:
        logging.warning(f"Compliance filter: moderation call failed, defaulting to safe. err={e}")
        return True, None


def check_summary(title_en: str = '', title_zh: str = '',
                  summary_en: str = '', summary_zh: str = '',
                  long_summary_en: str = '', long_summary_zh: str = '') -> Tuple[bool, Optional[str]]:
    """
    Checks whether the LLM's title + short summary + long summary are compliant. Any hit marks the whole piece unsafe.
    Used to filter articles before they enter the store. The source text is not reviewed (it is not shown publicly).
    Only the Chinese version is reviewed -- Aliyun's review reads Chinese more accurately, and the Chinese and English content share a source, so reviewing one is enough.
    """
    combined = '\n'.join(f for f in [title_zh, summary_zh, long_summary_zh] if f)
    safe, labels = check_text(combined)
    preview = (title_zh or title_en or '')[:40]
    if safe:
        logging.info(f"Compliance filter PASS [{preview}] len={len(combined)}")
    else:
        logging.warning(f"Compliance filter BLOCK [{preview}] labels={labels}")
    return safe, labels
