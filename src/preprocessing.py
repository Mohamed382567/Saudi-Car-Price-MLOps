import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def canonical_url(url: str) -> str:
    """Strips tracking fragments (#product_position=...) and query params to get the true ad URL."""
    if not url or pd.isna(url):
        return ""
    return str(url).split("#")[0].split("?")[0].strip()


def master_extension_cleaner(text):
    """Standardize car trims based on keywords using whole-word matching."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return 'Other'
    text = str(text).lower().replace('\t', ' ').strip()
    if text in ('', 'nan', 'none', 'unknown', 'other'):
        return 'Other'

    def contains_word(word_list, target_text):
        for word in word_list:
            if re.search(r'\b' + re.escape(word) + r'\b', target_text):
                return True
        return False

    # 1. Performance & Sport
    if contains_word(['sport', 'rs', 'gt', 'performance', 'amg', '63', 'f-sport', 'f sport', 'n line', 'srt', 'skyactive g', 'skyactiv'], text):
        return 'Sport/Performance'

    # 2. Offroad & 4x4
    if contains_word(['4x4', '4wd', 'double', 'sahara', 'unlimited', 'willys', 'jk', 'z71', 'at4', 'adventure', 'txl', 'gxr', 'vxr', 'gx', 'fj cruiser', 'جي كي'], text):
        return 'Offroad/4x4'

    # 3. Hybrid & Electric
    if contains_word(['hybrid', 'hev', 'phev', 'h ', 'electric', 'ev'], text):
        return 'Hybrid'

    # 4. Full Option & Luxury
    full_keywords = [
        'premium', 'full', 'elite', 'limited', 'platinum', 'signature', 'royal', 'vip',
        'calligraphy', 'titanium', 'prestige', 'vx', 'sl', 'le', 'grande', 'diamond',
        'black ed', 'grand touring', 'high line', 'ليمتد', 'فل'
    ]
    if contains_word(full_keywords, text):
        return 'Full Option'

    # 5. Mid Option & Comfort
    mid_keywords = [
        'smart', 'mid', 'comfort', 'classic', 'se', 'sv', 'sr', 'ex', 'gle', 'gls',
        'sel', 'trend', 'exclusive', 'design', 'hl', 'semi'
    ]
    if contains_word(mid_keywords, text):
        return 'Mid Option'

    # 6. Standard & Economy
    std_keywords = [
        'basic', 'fleet', 'gl', 'bse', 's', 'l', 'core', 'lx', 'ls', 'dx', 'xli', 'y',
        'base', 'std', 'xe', 'xl', 'dlx', 'cargo', 'van', 'بضاعة', 'ثلاجة', 'ركاب'
    ]
    if contains_word(std_keywords, text):
        return 'Standard'

    # 7. Specific Luxury/Engine Codes (e.g., V6, G500)
    if re.search(r'\b\w?\d{3,}\w?\b', text) and len(text) < 8:
        return text.upper()

    return 'Other'


def clean_numeric_string(value):
    """Extracts numbers from strings (e.g., '100,000 KM' -> 100000.0). Returns np.nan if invalid."""
    if value is None or value == '' or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    cleaned = re.sub(r'[^\d.]', '', str(value))
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def normalize_car_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Single Source of Truth for feature normalization shared across
    Scraping, Training, Tuning, and Live Inference.
    """
    df_norm = df.copy()

    # 1. Strip & Title Case for general categorical columns
    title_cols = ['brand', 'fuel', 'gear', 'origin', 'exterior_color', 'interior_color', 'model_name']
    for col in title_cols:
        if col in df_norm.columns:
            df_norm[col] = (
                df_norm[col]
                .fillna('Unknown')
                .astype(str)
                .str.strip()
                .replace({'': 'Unknown', 'nan': 'Unknown', 'None': 'Unknown', 'NaN': 'Unknown'})
                .str.title()
            )

    # 2. Condition: strictly lowercase (used, new)
    if 'condition' in df_norm.columns:
        df_norm['condition'] = (
            df_norm['condition']
            .fillna('used')
            .astype(str)
            .str.strip()
