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
            .replace({'': 'used', 'nan': 'used', 'None': 'used'})
            .str.lower()
        )

    # 3. Brand synonyms & acronyms
    if 'brand' in df_norm.columns:
        brand_map = {
            'Bmw': 'BMW',
            'Byd': 'BYD',
            'Mg': 'MG',
            'Gmc': 'GMC',
            'Mercedes-Benz': 'Mercedes',
            'Mercedes Benz': 'Mercedes',
            'ام جي': 'MG',
            'إم جي': 'MG',
        }
        df_norm['brand'] = df_norm['brand'].replace(brand_map)

    if 'origin' in df_norm.columns:
        origin_map = {'Gcc': 'GCC', 'Gulf': 'GCC', 'Usa': 'USA', 'Us': 'USA'}
        df_norm['origin'] = df_norm['origin'].replace(origin_map)

    if 'gear' in df_norm.columns:
        df_norm['gear'] = df_norm['gear'].replace({'Cvt': 'CVT'})

    if 'drivetrain' in df_norm.columns:
        df_norm['drivetrain'] = (
            df_norm['drivetrain']
            .fillna('Unknown')
            .astype(str)
            .str.strip()
            .replace({'': 'Unknown', 'nan': 'Unknown', 'None': 'Unknown'})
            .str.upper()
            .replace({
                '4X4': '4WD',
                'DOUBLE (4X4)': '4WD',
                'DOUBLE': '4WD',
                'ALL WHEEL DRIVE': 'AWD',
                'FRONT WHEEL DRIVE': 'FWD',
                'REAR WHEEL DRIVE': 'RWD'
            })
        )

    # 4. Color spelling unification (Gray -> Grey)
    for color_col in ['exterior_color', 'interior_color']:
        if color_col in df_norm.columns:
            df_norm[color_col] = df_norm[color_col].replace({
                'Gray': 'Grey',
                'Dark Gray': 'Dark Grey',
                'Silver Gray': 'Silver Grey'
            })

    # 5. Model Name standardization
    if 'model_name' in df_norm.columns:
        upper_models = {
            'Lx': 'LX', 'Is': 'IS', 'Nx': 'NX', 'Es': 'ES', 'Rx': 'RX', 'Ux': 'UX', 'Gx': 'GX', 'Ls': 'LS',
            'Rav4': 'RAV4', 'Cr-V': 'CR-V', 'Crv': 'CR-V', 'Hr-V': 'HR-V',
            'Es 350': 'ES', 'Es350': 'ES', 'Es 300H': 'ES',
            'Rx 350': 'RX', 'Rx350': 'RX',
            'Lx 570': 'LX', 'Lx 600': 'LX',
            'Is 300': 'IS', 'Is 350': 'IS',
        }
        df_norm['model_name'] = df_norm['model_name'].replace(upper_models)

    # 6. Extension / Trim standardization
    if 'extension_clean' in df_norm.columns and 'extension' in df_norm.columns:
        combined_ext = df_norm['extension_clean'].replace({'': np.nan, 'Unknown': np.nan, 'Other': np.nan}).combine_first(df_norm['extension'])
        df_norm['extension_clean'] = combined_ext.apply(master_extension_cleaner)
    elif 'extension_clean' in df_norm.columns:
        df_norm['extension_clean'] = df_norm['extension_clean'].apply(master_extension_cleaner)
    elif 'extension' in df_norm.columns:
        df_norm['extension_clean'] = df_norm['extension'].apply(master_extension_cleaner)
    else:
        df_norm['extension_clean'] = 'Other'

    # 7. Numeric cleaning (preserve 0 for Electric cars in cylinders & engine_size)
    if 'mileage' in df_norm.columns:
        df_norm['mileage'] = df_norm['mileage'].apply(clean_numeric_string).fillna(0.0)

    for col in ['year', 'seats']:
        if col in df_norm.columns:
            df_norm[col] = pd.to_numeric(df_norm[col], errors='coerce')

    is_electric = (
        df_norm['fuel'].astype(str).str.lower().eq('electric')
        if 'fuel' in df_norm.columns
        else pd.Series(False, index=df_norm.index)
    )

    if 'cylinders' in df_norm.columns:
        extracted = df_norm['cylinders'].astype(str).str.extract(r'(\d+)')[0]
        cyl_num = pd.to_numeric(extracted, errors='coerce')
        df_norm['cylinders'] = np.where(is_electric, cyl_num.fillna(0), cyl_num.replace(0, np.nan))

    if 'engine_size' in df_norm.columns:
        eng_num = df_norm['engine_size'].apply(clean_numeric_string)
        df_norm['engine_size'] = np.where(is_electric, eng_num.fillna(0.0), eng_num.replace(0.0, np.nan))

    return df_norm


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Training-time cleaning: applies shared normalization, drops incomplete rows,
    and removes price/mileage/year outliers.
    """
    df_clean = df.copy()

    # 1. Drop rows missing essential targets/identifiers
    essential_cols = [col for col in ['brand', 'model_name', 'price'] if col in df_clean.columns]
    if essential_cols:
        df_clean = df_clean.dropna(subset=essential_cols)

    # 2. Drop rows missing core technical features
    tech_columns = ['year', 'fuel', 'gear', 'condition', 'engine_size', 'mileage', 'cylinders', 'drivetrain']
    available_tech_cols = [col for col in tech_columns if col in df_clean.columns]
    if available_tech_cols:
        missing_tech_count = df_clean[available_tech_cols].isnull().sum(axis=1)
        df_clean = df_clean[missing_tech_count == 0]

    # 3. Apply shared feature normalization
    df_clean = normalize_car_features(df_clean)

    # 4. Outlier Filtering
    if 'price' in df_clean.columns:
        df_clean['price'] = pd.to_numeric(df_clean['price'], errors='coerce')
        df_clean = df_clean[(df_clean['price'] >= 10000) & (df_clean['price'] <= 1500000)]

    if 'mileage' in df_clean.columns:
        df_clean = df_clean[df_clean['mileage'] < 250000]

    if 'year' in df_clean.columns:
        df_clean = df_clean[df_clean['year'] >= 2016]

    return df_clean


def create_preprocessor():
    """Creates the transformation pipeline with median imputation for numerics."""
    categorical_features = [
        'brand', 'model_name', 'exterior_color', 'interior_color',
        'origin', 'fuel', 'gear', 'condition',
        'drivetrain', 'extension_clean'
    ]
    numerical_features = ['year', 'mileage', 'seats', 'cylinders', 'engine_size']

    cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    num_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    return ColumnTransformer(transformers=[
        ('num', num_pipe, numerical_features),
        ('cat', cat_pipe, categorical_features)
    ])
