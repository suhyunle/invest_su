from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Keyword weight table
# Format: keyword → (score, is_macro_indicator)
# Score 5 = FOMC급 시장 이동 이벤트
# Score 4 = 중요 기업/경제 이벤트
# Score 3 = 주목할 만한 섹터/테마
# Score 1-2 = 일반 뉴스 (LLM 분석 가치 낮음)
# ---------------------------------------------------------------------------
_KEYWORD_WEIGHTS: dict[str, tuple[int, bool]] = {
    # Macro — 최고 중요도
    "FOMC": (5, True),
    "Federal Reserve": (5, True),
    "연준": (5, True),
    "금리 인상": (5, True),
    "금리 인하": (5, True),
    "rate hike": (5, True),
    "rate cut": (5, True),
    "basis points": (4, True),
    "파월": (4, True),
    "Powell": (4, True),
    "Jerome Powell": (5, True),
    "CPI": (5, True),
    "소비자물가": (5, True),
    "consumer price": (5, True),
    "인플레이션": (5, True),
    "inflation": (5, True),
    "PCE": (5, True),
    "Core PCE": (5, True),
    "근원물가": (4, True),
    "실업률": (4, True),
    "unemployment": (4, True),
    "비농업 고용": (5, True),
    "nonfarm payrolls": (5, True),
    "NFP": (5, True),
    "GDP": (4, True),
    "국채금리": (4, True),
    "Treasury yield": (4, True),
    "yield curve": (4, True),
    "장단기 금리차": (4, True),
    "inverted yield": (4, True),
    "달러 인덱스": (3, True),
    "DXY": (3, True),
    "VIX": (3, True),
    "공포지수": (3, True),
    "PMI": (4, True),
    "ISM": (4, True),
    "경기침체": (4, True),
    "recession": (4, True),
    "soft landing": (4, True),
    "quantitative tightening": (4, True),
    "QT": (3, True),
    "QE": (3, True),
    "양적 긴축": (4, True),
    "양적 완화": (4, True),
    # Earnings — 실적 이벤트
    "실적": (4, False),
    "earnings": (4, False),
    "EPS beat": (5, False),
    "EPS miss": (5, False),
    "beat estimates": (4, False),
    "missed estimates": (4, False),
    "가이던스": (5, False),
    "guidance": (5, False),
    "outlook": (3, False),
    "revenue beat": (4, False),
    "revenue miss": (4, False),
    "어닝 서프라이즈": (4, False),
    "어닝 쇼크": (5, False),
    # Corporate events
    "수주": (3, False),
    "계약 체결": (3, False),
    "합병": (4, False),
    "인수": (4, False),
    "M&A": (4, False),
    "acquisition": (4, False),
    "merger": (4, False),
    "파산": (5, False),
    "bankruptcy": (5, False),
    "Chapter 11": (5, False),
    "임원 매도": (3, False),
    "insider selling": (3, False),
    "insider buying": (3, False),
    "자사주 매입": (3, False),
    "buyback": (3, False),
    "소송": (3, False),
    "lawsuit": (3, False),
    "SEC": (4, False),
    "DOJ": (4, False),
    "리콜": (3, False),
    "recall": (3, False),
    "CEO 교체": (4, False),
    "CEO resignation": (4, False),
    "분사": (3, False),
    "spinoff": (3, False),
    "IPO": (3, False),
    "상장": (3, False),
    # Geopolitics
    "관세": (4, True),
    "tariff": (4, True),
    "무역 전쟁": (4, True),
    "trade war": (4, True),
    "제재": (4, True),
    "sanctions": (4, True),
    "지정학": (3, True),
    "geopolitical": (3, True),
    "전쟁": (3, True),
    "war": (2, True),
    "군사": (3, True),
    "OPEC": (4, True),
    "유가": (3, True),
    "oil price": (3, True),
    "공급망": (3, True),
    "supply chain": (3, True),
    # Tech sectors
    "반도체": (3, False),
    "semiconductor": (3, False),
    "chip": (3, False),
    "TSMC": (3, False),
    "엔비디아": (3, False),
    "NVIDIA": (3, False),
    "AI": (3, False),
    "인공지능": (3, False),
    "ChatGPT": (3, False),
    "배터리": (3, False),
    "battery": (3, False),
    "전기차": (3, False),
    "EV": (3, False),
    "바이오": (3, False),
    "biotech": (3, False),
    "FDA": (4, False),
    "임상": (3, False),
    "clinical trial": (3, False),
    # Crypto (lower weight — high noise)
    "비트코인": (2, False),
    "Bitcoin": (2, False),
    "암호화폐": (2, False),
    "crypto": (2, False),
    "ETF 승인": (3, False),
}

# Ticker pattern: $AAPL or standalone 5-digit Korean code (005930)
_TICKER_US = re.compile(r"\$([A-Z]{1,5})")
_TICKER_KR = re.compile(r"\b(\d{6})\b")
_TICKER_NAME_KR = re.compile(
    r"(삼성전자|SK하이닉스|LG에너지솔루션|현대차|카카오|네이버|셀트리온|포스코|기아|삼성바이오)"
)

# Korean ticker name → code mapping (partial, extend as needed)
_KR_NAME_TO_CODE: dict[str, str] = {
    "삼성전자": "005930",
    "SK하이닉스": "000660",
    "LG에너지솔루션": "373220",
    "현대차": "005380",
    "카카오": "035720",
    "네이버": "035420",
    "셀트리온": "068270",
    "포스코": "005490",
    "기아": "000270",
    "삼성바이오": "207940",
}


class RuleBasedScorer:
    """
    Fast keyword-based pre-scorer.

    Runs before LLM to filter low-value news, cutting LLM costs by ~60-70%.
    Also extracts candidate tickers and macro flags to prime the LLM prompt.
    """

    def compute_pre_score(self, title: str, content: str | None = None) -> int:
        text = title + " " + (content or "")
        max_score = 1

        for keyword, (weight, _) in _KEYWORD_WEIGHTS.items():
            if keyword.lower() in text.lower():
                max_score = max(max_score, weight)
                if max_score == 5:
                    break  # can't go higher

        return max_score

    def is_macro_news(self, title: str, content: str | None = None) -> bool:
        text = title + " " + (content or "")
        for keyword, (_, is_macro) in _KEYWORD_WEIGHTS.items():
            if is_macro and keyword.lower() in text.lower():
                return True
        return False

    def extract_candidate_tickers(self, title: str, content: str | None = None) -> list[str]:
        text = title + " " + (content or "")
        tickers: set[str] = set()

        # US tickers: $AAPL style
        for match in _TICKER_US.finditer(text):
            tickers.add(match.group(1).upper())

        # Korean 6-digit codes
        for match in _TICKER_KR.finditer(text):
            tickers.add(match.group(1))

        # Korean company names → codes
        for match in _TICKER_NAME_KR.finditer(text):
            name = match.group(1)
            code = _KR_NAME_TO_CODE.get(name)
            if code:
                tickers.add(code)

        return sorted(tickers)

    def get_matched_keywords(self, title: str, content: str | None = None) -> list[str]:
        """Debug helper — returns which keywords fired."""
        text = title + " " + (content or "")
        return [kw for kw in _KEYWORD_WEIGHTS if kw.lower() in text.lower()]
