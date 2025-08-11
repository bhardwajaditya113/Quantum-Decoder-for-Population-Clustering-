# src/utils.py
import pycountry
import pandas as pd

def iso2_to_iso3(iso2):
    """Convert ISO2 to ISO3 using pycountry. Return original if not found."""
    if not iso2 or iso2.upper() == '': 
        return None
    try:
        country = pycountry.countries.get(alpha_2=iso2.upper())
        if country:
            return country.alpha_3
    except Exception:
        return None
    return None

def save_csv(df, path):
    df.to_csv(path, index=False)
