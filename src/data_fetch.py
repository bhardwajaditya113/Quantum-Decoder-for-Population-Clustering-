# src/data_fetch.py
"""
Fetch World Bank indicators for a range of years, pick the year with best coverage,
and write merged CSV of countries with all indicators present for that year.

Usage:
python src/data_fetch.py --start-year 2018 --end-year 2024 --out data/processed/worldbank_merged.csv
"""
import argparse
import requests
import pandas as pd
from tqdm import tqdm

INDICATORS = {
    'population': 'SP.POP.TOTL',
    'gdp_per_capita': 'NY.GDP.PCAP.CD',
    'life_expectancy': 'SP.DYN.LE00.IN',
    'literacy': 'SE.ADT.LITR.ZS'
}

WB_API_BASE = "https://api.worldbank.org/v2/country/all/indicator/{indicator}"

def fetch_indicator_for_year(indicator_code, year):
    url = WB_API_BASE.format(indicator=indicator_code)
    params = {"date": year, "format": "json", "per_page": 20000}
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    # data[1] contains list of records (data[0] is metadata)
    rows = []
    if len(data) < 2 or data[1] is None:
        return pd.DataFrame(columns=['iso2', 'country', indicator_code])
    for item in data[1]:
        country = item.get('country', {})
        iso2 = country.get('id')
        country_name = country.get('value')
        value = item.get('value')
        rows.append({'iso2': iso2, 'country': country_name, 'value': value})
    df = pd.DataFrame(rows).rename(columns={'value': indicator_code})
    return df

def build_merged_for_year(year):
    dfs = []
    for name, code in INDICATORS.items():
        df = fetch_indicator_for_year(code, year)
        df = df[['iso2', 'country', code]]
        dfs.append(df)
    # merge on iso2+country
    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on=['iso2','country'], how='outer')
    return merged

def choose_best_year(start_year, end_year):
    coverage = {}
    for year in range(start_year, end_year+1):
        merged = build_merged_for_year(year)
        complete = merged.dropna(subset=list(INDICATORS.values()))
        coverage[year] = len(complete)
        print(f"Year {year}: {coverage[year]} fully-populated country rows")
    # pick year with max complete rows
    best = max(coverage.items(), key=lambda kv: kv[1])
    return best[0], coverage

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--out", type=str, default="data/processed/worldbank_merged.csv")
    args = parser.parse_args()

    best_year, cov = choose_best_year(args.start_year, args.end_year)
    print("Selected best year:", best_year)
    merged = build_merged_for_year(best_year)
    # keep only rows with all indicators present
    final = merged.dropna(subset=list(INDICATORS.values())).copy()
    # cast numeric
    for code in INDICATORS.values():
        final[code] = pd.to_numeric(final[code], errors='coerce')
    final.to_csv(args.out, index=False)
    print("Wrote merged CSV to", args.out)
