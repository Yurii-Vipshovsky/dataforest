# DATAFOREST - DE test task: company matching

## What the script does
- Reads Dataset 1 and Dataset 2 CSV files
- Standardizes both schemas into a shared set of fields
  - company_name, street, city, state, country, postal, plus ids
- Normalizes text (whitespace, punctuation, case) and builds blocking indexes
- Produces:
  - merged.csv: left join from Dataset 1 to matched rows in Dataset 2
  - metrics.json: calculated matching metrics and thresholds used

## How matching works
1) Normalization
- company name
  - lowercase
  - punctuation removed
  - "&" -> "and"
  - legal suffixes removed from the end (inc, ltd, llc, corp, etc.)
- location
  - street: lowercase, punctuation removed, light abbreviation expansion (st, ave, rd, etc.)
  - city: lowercase, punctuation removed
  - state: uppercased, non-alphanumerics removed (ON, AB, PE, etc.)
  - country: mapped to canonical values (Canada, United States, United Kingdom when recognizable)
  - postal/zip: uppercased, keep only A-Z0-9, remove spaces and hyphens

2) Candidate generation (blocking)
For each Dataset 1 record, candidates from Dataset 2 are pulled by shared block keys, such as:
- same country
- same country + state + city
- same country + postal (full)
- same country + postal prefixes (first 3 and first 5)
- name prefix blocks (first char, first 6 chars)

3) Scoring and acceptance
- name_similarity: token-set similarity
- location_similarity: fraction of exact-overlap components after normalization
  - street, city, state, country, postal
- final_score = 0.75 * name_similarity + 0.25 * location_similarity

Accept a match if:
- final_score >= score_min
or
- name_similarity >= name_high (allows name-only match when location does not overlap)

If multiple candidates are very close, the script keeps multiple matches:
- all matches within within_best from the best score (capped to 10)

4) overlapping_locations column
- Lists which location components overlap exactly after normalization
- Example: city:Ottawa; state:ON; country:Canada
- If no location overlaps, the column is empty, but the match can still exist by name

## Metrics produced (metrics.json)
- match_rate_dataset1_to_dataset2
- pct_unmatched_dataset1
- pct_unmatched_dataset2
- pct_unmatched_overall
- pct_one_to_many_dataset1
- avg_matches_per_matched_dataset1_record
- avg_match_score
- location_overlap_rate_among_matches

## Data quality issues this approach handles
- inconsistent casing (CHARLOTTETOWN vs Charlottetown)
- padded fixed-width strings in Dataset 2 (many trailing spaces)
- punctuation differences and commas in address fields
- Canadian postal codes with or without spaces (C1E 2B7 vs C1E2B7)
- missing values in some address lines

## How to run

Install dependencies:
- pip install pandas
Or 
- pip install -r requirements.txt

Run:
- python match_companies.py --dataset1 dataset1.csv --dataset2 dataset2.csv --out merged.csv --report metrics.json

Tune thresholds if needed:
- --name-min 0.8
- --score-min 0.8
- --name-high 0.9
- --within-best 0.02
