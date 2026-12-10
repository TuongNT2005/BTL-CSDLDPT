"""Đọc file cấu hình config.json và cung cấp đường dẫn, số chiều đặc trưng."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
CONFIG_PATH = CODE_DIR / 'config.json'
DATABASE_PATH = CODE_DIR / 'wine_database.db'
IMAGES_DIR = PROJECT_DIR / 'wine_images'


def load_config(path=CONFIG_PATH):
    try:
        config = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as error:
        raise ValueError(f'Không đọc được cấu hình {path}: {error}') from error
    return config


def feature_dimensions(config):
    features = config['features']
    return {
        'gch': math.prod(features['gch']['hsv_bins']),
        'rch': math.prod(features['rch']['hsv_bins']) * features['rch']['regions'],
        'tp': features['tp']['slices'],
        'lbp': 256,
    }


def config_key(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode('utf-8')).hexdigest()[:16]
