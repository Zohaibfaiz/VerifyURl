"""URL-only lexical / structural feature extraction.

Design rules
------------
* Pure string processing - the URL is **never** requested or opened.
* Identical code path for every dataset => "consistent feature definitions".
* Malformed / missing URLs never raise; they produce an all-zero row with
  ``ValidURL = 0`` so downstream code can filter them.
* Feature names follow the PhiUSIIL naming (including its "Degits" / "Spacial"
  spellings) so results are directly comparable with the original paper.

Every feature is documented in ``FEATURE_DOCS`` which is also served by the
API (``GET /api/features``) and shown in the UI.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Documentation of each feature (name -> (group, description))
# ----------------------------------------------------------------------------
FEATURE_DOCS: dict[str, tuple[str, str]] = {
    # basic
    "URLLength": ("basic", "Number of characters in the full URL string."),
    "HostnameLength": ("basic", "Number of characters in the hostname (netloc without port/userinfo)."),
    "PathLength": ("basic", "Number of characters in the path component."),
    "QueryLength": ("basic", "Number of characters in the query string (after '?')."),
    "NoOfDotsInURL": ("basic", "Count of '.' characters in the URL."),
    "NoOfHyphensInURL": ("basic", "Count of '-' characters in the URL."),
    "NoOfUnderscoresInURL": ("basic", "Count of '_' characters in the URL."),
    "NoOfDegitsInURL": ("basic", "Count of digits 0-9 in the URL."),
    "NoOfLettersInURL": ("basic", "Count of alphabetic characters in the URL."),
    "NoOfQMarkInURL": ("basic", "Count of '?' characters."),
    "NoOfEqualsInURL": ("basic", "Count of '=' characters."),
    "NoOfAmpersandInURL": ("basic", "Count of '&' characters."),
    "NoOfSlashesInURL": ("basic", "Count of '/' characters in the canonical URL (scheme '//' excluded)."),
    "NoOfOtherSpecialCharsInURL": ("basic", "Special characters that are not letters, digits, '?', '=', '&'."),
    "NoOfObfuscatedChar": ("basic", "Number of percent-encoded triplets (%XX) or '@' in the URL."),
    # ratios / statistics
    "DegitRatioInURL": ("statistical", "NoOfDegitsInURL / URLLength."),
    "LetterRatioInURL": ("statistical", "NoOfLettersInURL / URLLength."),
    "SpacialCharRatioInURL": ("statistical", "(All non-alphanumeric characters) / URLLength."),
    "ObfuscationRatio": ("statistical", "NoOfObfuscatedChar / URLLength."),
    "URLEntropy": ("statistical", "Shannon entropy (bits/char) of the URL string."),
    "HostEntropy": ("statistical", "Shannon entropy (bits/char) of the hostname."),
    "AvgPathSegmentLength": ("statistical", "Mean length of non-empty '/'-separated path segments."),
    "LongestTokenLength": ("statistical", "Length of the longest alphanumeric token in the URL."),
    # domain
    "NoOfSubDomain": ("domain", "Number of labels before the registrable domain (e.g. a.b.example.com -> 2)."),
    "DomainLength": ("domain", "Length of the registrable domain label + TLD (example.com -> 11)."),
    "TLDLength": ("domain", "Length of the top-level domain string."),
    "IsCommonTLD": ("domain", "1 if TLD in {com, org, net, edu, gov}."),
    "IsDomainIP": ("domain", "1 if the hostname is an IPv4 / IPv6 literal."),
    "HasPortInURL": ("domain", "1 if an explicit port is present."),
    "HasPunycode": ("domain", "1 if any hostname label starts with 'xn--'."),
    "DigitsInHost": ("domain", "Count of digits inside the hostname."),
    "HyphensInHost": ("domain", "Count of '-' inside the hostname."),
    # structure
    "NoOfParams": ("structure", "Number of query parameters (key[=value] pairs)."),
    "PathDepth": ("structure", "Number of non-empty path segments."),
    "IsHTTPS": ("structure", "1 if the URL scheme is https (0 for http or missing scheme)."),
    "HasExplicitScheme": ("structure", "1 if the stored URL string starts with a scheme (http:// or https://). "
                                       "Pure dataset-formatting artefact - kept deliberately as a shortcut probe."),
    "HasWWW": ("structure", "1 if the hostname starts with 'www.'."),
    "HasAtSymbol": ("structure", "1 if '@' appears in the URL authority/userinfo (credential/host spoofing)."),
    "SuspiciousKeywordCount": ("structure", "Occurrences of credential/finance keywords "
                                            "(login, secure, account, verify, update, bank, ...)."),
    "ValidURL": ("meta", "1 if the string could be parsed as a URL (rows with 0 are dropped upstream)."),
}

FEATURE_NAMES: list[str] = [k for k in FEATURE_DOCS if k != "ValidURL"]
ALL_COLUMNS: list[str] = FEATURE_NAMES + ["ValidURL"]

# Features that are **ratios** derived from counts / URLLength; the robustness
# module recomputes them when it flips a count so the sample stays consistent.
RATIO_DEPENDENCIES = {
    "DegitRatioInURL": "NoOfDegitsInURL",
    "LetterRatioInURL": "NoOfLettersInURL",
    "ObfuscationRatio": "NoOfObfuscatedChar",
}

_SUSPICIOUS = ("login", "signin", "secure", "account", "verify", "update", "bank",
               "confirm", "password", "paypal", "webscr", "ebay", "wallet", "support")
_COMMON_TLD = {"com", "org", "net", "edu", "gov"}
_IPV4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_PCT = re.compile(r"%[0-9a-fA-F]{2}")
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
# Small set of two-level public suffixes so ``example.co.uk`` is split correctly
# (without shipping the full public-suffix list / making network requests).
_SECOND_LEVEL = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _split_host(host: str) -> tuple[list[str], str, str]:
    """Return (labels, registrable_domain, tld) for a hostname (offline heuristic)."""
    labels = [l for l in host.split(".") if l]
    if not labels:
        return [], "", ""
    if len(labels) == 1:
        return labels, labels[0], ""
    tld = labels[-1]
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL:
        return labels, ".".join(labels[-3:]), ".".join(labels[-2:])
    return labels, ".".join(labels[-2:]), tld


def _zero_row() -> dict[str, float]:
    row = {k: 0.0 for k in ALL_COLUMNS}
    return row


def canonical_url(s: str) -> str:
    """Canonical *lexical* form used for every count / length / entropy feature.

    Removes presentation-only decorations that differ between dataset collections but
    carry no phishing meaning:  the scheme (``https://``), a leading ``www.`` and the
    trailing ``/`` of a bare homepage.  ``https://www.github.com/`` and ``github.com``
    therefore yield identical lexical features.  (Scheme / www presence are still
    exposed - and audited by FSS - through ``IsHTTPS`` / ``HasWWW`` / ``HasExplicitScheme``.)

    Audit that motivated this: 100% of benign URLs in PhiUSIIL and PhishOFE are
    ``https://www.<host>`` with NO trailing slash, whereas their phishing homepages are
    mostly ``https://<host>/`` - so raw URLLength / dots / slashes leaked the *format*
    of the string instead of anything about phishing.
    """
    c = _SCHEME.sub("", s.strip(), count=1)
    if c[:4].lower() == "www.":
        c = c[4:]
    # bare homepage 'host/'  ->  'host'  (keep any path / query / fragment untouched)
    if c.endswith("/") and c.count("/") == 1 and "?" not in c and "#" not in c:
        c = c[:-1]
    return c


def extract_url_features(url: object) -> dict[str, float]:
    """Extract the feature dictionary for one URL. Never raises."""
    if url is None or (isinstance(url, float) and math.isnan(url)):
        return _zero_row()
    s = str(url).strip()
    if not s or len(s) > 8192:           # reject empty / absurdly long strings
        return _zero_row()
    try:
        has_scheme = bool(_SCHEME.match(s))
        parse_target = s if has_scheme else "//" + s.lstrip("/")
        parts = urlsplit(parse_target)
        scheme = parts.scheme.lower() if has_scheme else ""
        netloc = parts.netloc
        host = (parts.hostname or "").lower()
        try:
            port = parts.port
        except ValueError:
            port = None
    except ValueError:
        return _zero_row()
    if not host:
        return _zero_row()

    # ---- presentation flags come from the ORIGINAL string ... -----------------
    flag_https = float(scheme == "https")
    flag_scheme = float(has_scheme)
    flag_www = float(host.startswith("www."))
    # ---- ... every lexical statistic is computed on the CANONICAL string -------
    s = canonical_url(s)
    if host.startswith("www."):
        host = host[4:]
    try:
        parts = urlsplit("//" + s)
        netloc = parts.netloc
    except ValueError:
        return _zero_row()
    if not host or not s:
        return _zero_row()

    n = len(s)
    digits = sum(ch.isdigit() for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    qmark = s.count("?")
    equals = s.count("=")
    amp = s.count("&")
    other_special = n - letters - digits - qmark - equals - amp
    non_alnum = n - letters - digits
    obf = len(_PCT.findall(s)) + netloc.count("@")

    path = parts.path or ""
    query = parts.query or ""
    segs = [x for x in path.split("/") if x]
    labels, reg_domain, tld = _split_host(host)
    is_ip = bool(_IPV4.match(host)) or (":" in host)
    n_sub = 0 if is_ip else max(0, len(labels) - (len(reg_domain.split(".")) if reg_domain else 0))
    params = [p for p in query.split("&") if p] if query else []
    tokens = _TOKEN.findall(s)
    low = s.lower()

    return {
        "URLLength": float(n),
        "HostnameLength": float(len(host)),
        "PathLength": float(len(path)),
        "QueryLength": float(len(query)),
        "NoOfDotsInURL": float(s.count(".")),
        "NoOfHyphensInURL": float(s.count("-")),
        "NoOfUnderscoresInURL": float(s.count("_")),
        "NoOfDegitsInURL": float(digits),
        "NoOfLettersInURL": float(letters),
        "NoOfQMarkInURL": float(qmark),
        "NoOfEqualsInURL": float(equals),
        "NoOfAmpersandInURL": float(amp),
        "NoOfSlashesInURL": float(s.count("/")),
        "NoOfOtherSpecialCharsInURL": float(other_special),
        "NoOfObfuscatedChar": float(obf),
        "DegitRatioInURL": digits / n,
        "LetterRatioInURL": letters / n,
        "SpacialCharRatioInURL": non_alnum / n,
        "ObfuscationRatio": obf / n,
        "URLEntropy": _entropy(s),
        "HostEntropy": _entropy(host),
        "AvgPathSegmentLength": float(np.mean([len(x) for x in segs])) if segs else 0.0,
        "LongestTokenLength": float(max((len(t) for t in tokens), default=0)),
        "NoOfSubDomain": float(n_sub),
        "DomainLength": float(len(reg_domain)),
        "TLDLength": float(len(tld)),
        "IsCommonTLD": float(tld in _COMMON_TLD),
        "IsDomainIP": float(is_ip),
        "HasPortInURL": float(port is not None),
        "HasPunycode": float(any(l.startswith("xn--") for l in labels)),
        "DigitsInHost": float(sum(c.isdigit() for c in host)),
        "HyphensInHost": float(host.count("-")),
        "NoOfParams": float(len(params)),
        "PathDepth": float(len(segs)),
        "IsHTTPS": flag_https,
        "HasExplicitScheme": flag_scheme,
        "HasWWW": flag_www,
        "HasAtSymbol": float("@" in netloc),
        "SuspiciousKeywordCount": float(sum(low.count(k) for k in _SUSPICIOUS)),
        "ValidURL": 1.0,
    }


def extract_features_df(urls: pd.Series | list[str]) -> pd.DataFrame:
    """Vectorised wrapper: returns a float32 DataFrame (one row per URL, same index)."""
    s = pd.Series(urls) if not isinstance(urls, pd.Series) else urls
    rows = [extract_url_features(u) for u in s.tolist()]
    return pd.DataFrame(rows, index=s.index, columns=ALL_COLUMNS).astype("float32")


def extract_tld(url: object) -> str:
    """Return the TLD string (display / EDA only - never used as a model input)."""
    f = str(url) if url is not None else ""
    try:
        s = f if _SCHEME.match(f) else "//" + f.lstrip("/")
        host = (urlsplit(s).hostname or "").lower()
    except ValueError:
        return ""
    return _split_host(host)[2]


def extract_domain(url: object) -> str:
    """Registrable domain, used for domain-overrepresentation analysis."""
    f = str(url) if url is not None else ""
    try:
        s = f if _SCHEME.match(f) else "//" + f.lstrip("/")
        host = (urlsplit(s).hostname or "").lower()
    except ValueError:
        return ""
    return _split_host(host)[1]


def normalize_url_for_overlap(url: object) -> str:
    """Canonical form used for exact-overlap (leakage) detection across datasets.

    Lower-cases, strips scheme, leading ``www.`` and trailing slashes so that
    ``https://www.Example.com/`` and ``example.com`` are treated as the same URL.
    """
    s = str(url).strip().lower() if url is not None else ""
    s = _SCHEME.sub("", s)
    if s.startswith("www."):
        s = s[4:]
    return s.rstrip("/")
