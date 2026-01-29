#!/usr/bin/env python3
# match_companies.py
#
# Objective:
# - Match companies between two datasets based on company names and locations
# - Output merged CSV (Dataset 1 as left table) and metrics report (JSON)

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from difflib import SequenceMatcher


LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
    "llc", "plc", "gmbh", "ag", "sa", "sarl", "bv", "oy", "ab", "as", "kg", "kgaa",
    "lp", "llp", "pte", "pty", "sro", "spzoo", "sp zoo", "spółka", "spolka",
}
STOPWORDS = {"the", "and", "&"}


def _collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def normalize_text(s: Optional[str]) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return _collapse_ws(str(s))


def normalize_country(s: Optional[str]) -> str:
    s = normalize_text(s).lower()
    if not s:
        return ""
    s = re.sub(r"[^\w\s]", " ", s)
    s = _collapse_ws(s)
    mapping = {
        "ca": "canada",
        "can": "canada",
        "canada": "canada",
        "us": "united states",
        "usa": "united states",
        "united states": "united states",
        "uk": "united kingdom",
        "gb": "united kingdom",
        "great britain": "united kingdom",
    }
    return mapping.get(s, s)


def normalize_postal(s: Optional[str]) -> str:
    s = normalize_text(s).upper()
    if not s:
        return ""
    # Keep only letters/digits, remove spaces/hyphens
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def normalize_state(s: Optional[str]) -> str:
    s = normalize_text(s).upper()
    if not s:
        return ""
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def normalize_city(s: Optional[str]) -> str:
    s = normalize_text(s).lower()
    if not s:
        return ""
    s = re.sub(r"[^\w\s]", " ", s)
    return _collapse_ws(s)


def normalize_street(s: Optional[str]) -> str:
    s = normalize_text(s).lower()
    if not s:
        return ""
    s = re.sub(r"[^\w\s]", " ", s)
    s = _collapse_ws(s)
    # Light abbreviation normalization
    repl = {
        " st ": " street ",
        " ave ": " avenue ",
        " blvd ": " boulevard ",
        " rd ": " road ",
        " dr ": " drive ",
        " hwy ": " highway ",
        " ste ": " suite ",
        " unit ": " unit ",
    }
    s2 = f" {s} "
    for k, v in repl.items():
        s2 = s2.replace(k, v)
    return _collapse_ws(s2)


def normalize_company_name(name: Optional[str]) -> str:
    s = normalize_text(name).lower()
    if not s:
        return ""
    s = s.replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = _collapse_ws(s)
    tokens = [t for t in s.split(" ") if t and t not in STOPWORDS]
    # Drop legal suffixes at end (possibly multiple)
    while tokens and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def token_set_ratio(a: str, b: str) -> float:
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0.0
    # Fallback approximation
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa or not sb:
        return 0.0
    inter = " ".join(sorted(sa & sb))
    da = " ".join(sorted(sa - sb))
    db = " ".join(sorted(sb - sa))
    # Similarity between intersection-heavy strings
    x = f"{inter} {da}".strip()
    y = f"{inter} {db}".strip()
    return SequenceMatcher(None, x, y).ratio()


def seq_ratio(a: str, b: str) -> float:
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


@dataclass(frozen=True)
class CompanyRow:
    rec_id: str
    name_raw: str
    street_raw: str
    city_raw: str
    state_raw: str
    country_raw: str
    postal_raw: str

    name_norm: str
    street_norm: str
    city_norm: str
    state_norm: str
    country_norm: str
    postal_norm: str

    @staticmethod
    def from_series(s: pd.Series, prefix: str) -> "CompanyRow":
        rec_id = str(s[f"{prefix}rec_id"])
        name_raw = normalize_text(s[f"{prefix}company_name"])
        street_raw = normalize_text(s[f"{prefix}street"])
        city_raw = normalize_text(s[f"{prefix}city"])
        state_raw = normalize_text(s[f"{prefix}state"])
        country_raw = normalize_text(s[f"{prefix}country"])
        postal_raw = normalize_text(s[f"{prefix}postal"])

        return CompanyRow(
            rec_id=rec_id,
            name_raw=name_raw,
            street_raw=street_raw,
            city_raw=city_raw,
            state_raw=state_raw,
            country_raw=country_raw,
            postal_raw=postal_raw,
            name_norm=normalize_company_name(name_raw),
            street_norm=normalize_street(street_raw),
            city_norm=normalize_city(city_raw),
            state_norm=normalize_state(state_raw),
            country_norm=normalize_country(country_raw),
            postal_norm=normalize_postal(postal_raw),
        )

    def block_keys(self) -> List[str]:
        keys: List[str] = []
        if self.country_norm:
            keys.append(f"country={self.country_norm}")
        if self.country_norm and self.state_norm and self.city_norm:
            keys.append(f"csc={self.country_norm}|{self.state_norm}|{self.city_norm}")
        if self.country_norm and self.city_norm:
            keys.append(f"cc={self.country_norm}|{self.city_norm}")
        if self.postal_norm:
            keys.append(f"postal={self.country_norm}|{self.postal_norm}")
            # Prefix blocks
            if len(self.postal_norm) >= 3:
                keys.append(f"postal3={self.country_norm}|{self.postal_norm[:3]}")
            if len(self.postal_norm) >= 5:
                keys.append(f"postal5={self.country_norm}|{self.postal_norm[:5]}")
        # Name-based block (light)
        if self.name_norm:
            keys.append(f"name1={self.name_norm[:1]}")
            keys.append(f"name6={self.name_norm[:6]}")
        return keys


def detect_and_standardize(df: pd.DataFrame, dataset_label: str) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}
    def pick(*candidates: str) -> Optional[str]:
        for c in candidates:
            if c.lower() in cols:
                return cols[c.lower()]
        return None

    # Add here new column names from different csv
    # id fields
    cust = pick("custnmbr")
    addr = pick("addrcode")

    name = pick("custname")

    # street fields differ between datasets
    s1 = pick("sstreet1", "address1")
    s2 = pick("sstreet2", "address2")
    s3 = pick("address3")

    city = pick("scity", "city")
    state = pick("sprovstate","state")
    country = pick("scountry", "country")
    postal = pick("spostalzip", "zip")

    if name is None:
        raise ValueError(f"{dataset_label}: cannot find company name column")

    # Build standardized columns
    out = pd.DataFrame()
    if cust is not None:
        out["custnmbr"] = df[cust].astype(str)
    else:
        out["custnmbr"] = ""
    if addr is not None:
        out["addrcode"] = df[addr].astype(str)
    else:
        out["addrcode"] = ""

    out["company_name"] = df[name].astype(str)

    street_parts = []
    if s1 is not None:
        street_parts.append(df[s1].astype(str))
    if s2 is not None:
        street_parts.append(df[s2].astype(str))
    if s3 is not None:
        street_parts.append(df[s3].astype(str))
    if street_parts:
        street = street_parts[0]
        for p in street_parts[1:]:
            street = street.where(p.isna() | (p.astype(str).str.strip() == ""), street + " " + p)
        out["street"] = street.astype(str)
    else:
        out["street"] = ""

    out["city"] = df[city].astype(str) if city is not None else ""
    out["state"] = df[state].astype(str) if state is not None else ""
    out["country"] = df[country].astype(str) if country is not None else ""
    out["postal"] = df[postal].astype(str) if postal is not None else ""

    out["rec_id"] = (out["custnmbr"].astype(str).str.strip() + "|" + out["addrcode"].astype(str).str.strip()).str.strip("|")
    # If ids are missing, fall back to row index
    missing = out["rec_id"].eq("") | out["rec_id"].eq("|")
    out.loc[missing, "rec_id"] = dataset_label + "|" + out.loc[missing].index.astype(str)

    # Clean whitespace padding
    for c in ["company_name", "street", "city", "state", "country", "postal"]:
        out[c] = out[c].map(normalize_text)

    return out


def location_overlap(a: CompanyRow, b: CompanyRow) -> Tuple[List[str], float]:
    overlaps: List[str] = []
    denom = 0
    num = 0

    def check(field: str, av: str, bv: str, raw: str) -> None:
        nonlocal denom, num, overlaps
        denom += 1
        if av and bv and av == bv:
            num += 1
            overlaps.append(f"{field}:{raw}")

    check("street", a.street_norm, b.street_norm, a.street_raw)
    check("city", a.city_norm, b.city_norm, a.city_raw)
    check("state", a.state_norm, b.state_norm, a.state_raw)
    check("country", a.country_norm, b.country_norm, a.country_raw)
    check("postal", a.postal_norm, b.postal_norm, a.postal_raw)

    sim = (num / denom) if denom else 0.0
    return overlaps, sim


def build_block_index(rows: List[CompanyRow]) -> Dict[str, List[int]]:
    idx: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        for k in r.block_keys():
            idx.setdefault(k, []).append(i)
    return idx


def match_datasets(
    left: pd.DataFrame,
    right: pd.DataFrame,
    thresholds: Dict[str, float],
    max_candidates: int = 500,
    keep_top: int = 10,
) -> Tuple[pd.DataFrame, Dict]:
    left_rows = [CompanyRow.from_series(s, prefix="l_") for _, s in left.iterrows()]
    right_rows = [CompanyRow.from_series(s, prefix="r_") for _, s in right.iterrows()]

    r_index = build_block_index(right_rows)

    matches: List[Dict] = []
    matched_right_ids: set[str] = set()
    left_to_right: Dict[str, List[str]] = {}

    for lr in left_rows:
        # Candidate retrieval from multiple blocks
        cand_idx: set[int] = set()
        for k in lr.block_keys():
            for i in r_index.get(k, []):
                cand_idx.add(i)

        # If block retrieval found nothing, fall back to name6 on entire right (still bounded)
        if not cand_idx and lr.name_norm:
            k = f"name6={lr.name_norm[:6]}"
            for i in r_index.get(k, []):
                cand_idx.add(i)

        # Hard cap candidates to avoid worst-case runtime
        cand_list = list(cand_idx)
        if len(cand_list) > max_candidates:
            cand_list = cand_list[:max_candidates]

        scored: List[Tuple[float, int, float, float, List[str]]] = []
        for i in cand_list:
            rr = right_rows[i]
            name_sim = token_set_ratio(lr.name_norm, rr.name_norm)
            if name_sim < thresholds["name_min"]:
                continue

            overlaps, loc_sim = location_overlap(lr, rr)
            # Extra location hints when not exact match
            if loc_sim == 0.0:
                # give partial credit
                if lr.city_norm and rr.city_norm and lr.city_norm == rr.city_norm:
                    loc_sim = max(loc_sim, 0.2)
                if lr.postal_norm and rr.postal_norm and lr.postal_norm[:3] == rr.postal_norm[:3]:
                    loc_sim = max(loc_sim, 0.25)

            score = thresholds["name_w"] * name_sim + thresholds["loc_w"] * loc_sim

            accept = (score >= thresholds["score_min"]) or (name_sim >= thresholds["name_high"])
            if not accept:
                continue

            scored.append((score, i, name_sim, loc_sim, overlaps))

        scored.sort(reverse=True, key=lambda t: t[0])

        selected: List[Tuple[float, int, float, float, List[str]]] = []
        if scored:
            best = scored[0][0]
            for t in scored[:keep_top]:
                if t[0] >= thresholds["score_min"] and (t[0] >= best - thresholds["within_best"]):
                    selected.append(t)

        if not selected:
            matches.append({
                "l_rec_id": lr.rec_id,
                "r_rec_id": "",
                "match_score": "",
                "name_similarity": "",
                "location_similarity": "",
                "overlapping_locations": "",
                "match_mode": "",
            })
            left_to_right.setdefault(lr.rec_id, [])
            continue

        for score, i, name_sim, loc_sim, overlaps in selected:
            rr = right_rows[i]
            matched_right_ids.add(rr.rec_id)
            left_to_right.setdefault(lr.rec_id, []).append(rr.rec_id)

            overlaps_str = "; ".join(overlaps) if overlaps else ""
            match_mode = "name_and_location" if overlaps else "name_only"

            matches.append({
                "l_rec_id": lr.rec_id,
                "r_rec_id": rr.rec_id,
                "match_score": round(score, 6),
                "name_similarity": round(name_sim, 6),
                "location_similarity": round(loc_sim, 6),
                "overlapping_locations": overlaps_str,
                "match_mode": match_mode,
            })

    mdf = pd.DataFrame(matches)

    # Merge back raw/standardized columns (left is required, right is optional)
    left_raw = left.rename(columns=lambda c: c[2:] if c.startswith("l_") else c).copy()
    right_raw = right.rename(columns=lambda c: c[2:] if c.startswith("r_") else c).copy()

    out = (
        mdf.merge(left_raw.add_prefix("d1_"), left_on="l_rec_id", right_on="d1_rec_id", how="left")
        .merge(right_raw.add_prefix("d2_"), left_on="r_rec_id", right_on="d2_rec_id", how="left")
    )

    # Metrics
    n_left = len(left)
    n_right = len(right)
    left_has_match = mdf.groupby("l_rec_id")["r_rec_id"].apply(lambda s: (s != "").any())
    match_rate = float(left_has_match.mean()) if len(left_has_match) else 0.0

    left_match_counts = mdf.groupby("l_rec_id")["r_rec_id"].apply(lambda s: (s != "").sum())
    one_to_many = float((left_match_counts > 1).mean()) if len(left_match_counts) else 0.0

    right_matched = matched_right_ids
    pct_right_unmatched = float((n_right - len(right_matched)) / n_right) if n_right else 0.0

    pct_left_unmatched = float((n_left - int(left_has_match.sum())) / n_left) if n_left else 0.0

    # Overall unmatched across both datasets (share of records that are unmatched in crosswalk)
    overall_unmatched = float(( (n_left - int(left_has_match.sum())) + (n_right - len(right_matched)) ) / (n_left + n_right)) if (n_left + n_right) else 0.0

    # Score summaries (only real matches)
    matched_only = mdf[mdf["r_rec_id"] != ""].copy()
    if len(matched_only):
        avg_score = float(pd.to_numeric(matched_only["match_score"]).mean())
        overlap_rate = float((matched_only["overlapping_locations"].astype(str).str.len() > 0).mean())
        avg_matches_per_matched_left = float(left_match_counts[left_match_counts > 0].mean())
    else:
        avg_score = 0.0
        overlap_rate = 0.0
        avg_matches_per_matched_left = 0.0

    report = {
        "counts": {
            "dataset1_records": n_left,
            "dataset2_records": n_right,
            "dataset1_matched_records": int(left_has_match.sum()),
            "dataset2_matched_records": int(len(right_matched)),
        },
        "metrics": {
            "match_rate_dataset1_to_dataset2": match_rate,
            "pct_unmatched_dataset1": pct_left_unmatched,
            "pct_unmatched_dataset2": pct_right_unmatched,
            "pct_unmatched_overall": overall_unmatched,
            "pct_one_to_many_dataset1": one_to_many,
            "avg_matches_per_matched_dataset1_record": avg_matches_per_matched_left,
            "avg_match_score": avg_score,
            "location_overlap_rate_among_matches": overlap_rate,
        },
        "thresholds": thresholds,
        "notes": {
            "location_overlap_definition": "Exact equality after normalization for each component: street, city, state, country, postal. Column overlapping_locations lists the components that match.",
            "matching_rows": "Output includes one row per dataset1 record x matched dataset2 record. Unmatched dataset1 records appear with empty dataset2 columns.",
        },
    }

    return out, report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset1", required=True, help="Path to Dataset 1 CSV")
    p.add_argument("--dataset2", required=True, help="Path to Dataset 2 CSV")
    p.add_argument("--out", default="merged.csv", help="Output merged CSV path")
    p.add_argument("--report", default="metrics.json", help="Output metrics JSON path")

    # Thresholds and weights
    p.add_argument("--name-min", type=float, default=0.8, help="Minimum company name similarity to consider candidate")
    p.add_argument("--name-high", type=float, default=0.95, help="High name similarity that can match even if location does not overlap")
    p.add_argument("--score-min", type=float, default=0.8, help="Minimum final score to accept match")
    p.add_argument("--name-weight", type=float, default=0.75, help="Weight for name similarity")
    p.add_argument("--loc-weight", type=float, default=0.25, help="Weight for location similarity")
    p.add_argument("--within-best", type=float, default=0.02, help="Keep additional matches within this margin from best score")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    d1 = pd.read_csv(args.dataset1, dtype=str, keep_default_na=False)
    d2 = pd.read_csv(args.dataset2, dtype=str, keep_default_na=False)

    d1s = detect_and_standardize(d1, dataset_label="d1")
    d2s = detect_and_standardize(d2, dataset_label="d2")

    left = d1s.rename(columns={
        "rec_id": "rec_id",
        "company_name": "company_name",
        "street": "street",
        "city": "city",
        "state": "state",
        "country": "country",
        "postal": "postal",
        "custnmbr": "custnmbr",
        "addrcode": "addrcode",
    }).copy()
    right = d2s.rename(columns={
        "rec_id": "rec_id",
        "company_name": "company_name",
        "street": "street",
        "city": "city",
        "state": "state",
        "country": "country",
        "postal": "postal",
        "custnmbr": "custnmbr",
        "addrcode": "addrcode",
    }).copy()

    # Prefix columns for CompanyRow builder
    left_pref = left.add_prefix("l_")
    right_pref = right.add_prefix("r_")

    thresholds = {
        "name_min": float(args.name_min),
        "name_high": float(args.name_high),
        "score_min": float(args.score_min),
        "name_w": float(args.name_weight),
        "loc_w": float(args.loc_weight),
        "within_best": float(args.within_best),
    }

    merged, report = match_datasets(left_pref, right_pref, thresholds=thresholds)

    merged.to_csv(args.out, index=False)

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("Done")
    print(f"Merged CSV: {args.out}")
    print(f"Metrics report: {args.report}")


if __name__ == "__main__":
    main()
