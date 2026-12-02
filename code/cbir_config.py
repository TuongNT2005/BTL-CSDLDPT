"""Đọc và kiểm tra config.json. Tham số được truyền rõ ràng giữa các module."""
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
FEATURE_NAMES = ('gch', 'rch', 'tp', 'lbp')
DEFAULT_CLUSTERING = {'enabled': True, 'n_clusters': 16, 'minimum_candidates': 100,
                      'max_iter': 100, 'seed': 0}


def positive_integer(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f'{label} phải là số nguyên dương.')


def check_bins(bins, label):
    if not isinstance(bins, list) or len(bins) != 3:
        raise ValueError(f'{label} cần ba số bin H, S, V, ví dụ [8, 4, 4].')
    for number, maximum in zip(bins, (180, 256, 256)):
        positive_integer(number, label)
        if number > maximum:
            raise ValueError(f'{label}: số bin vượt phạm vi HSV của OpenCV.')
    if math.prod(bins) > 65536:
        raise ValueError(f'{label} vượt giới hạn 65.536 bin.')


def validate_config(config):
    """Báo lỗi trước khi đụng đến CSDL; không sửa dữ liệu cấu hình của người gọi."""
    config = deepcopy(config)
    try:
        config.setdefault('clustering', deepcopy(DEFAULT_CLUSTERING))
        if set(config) != {'name', 'preprocessing', 'features', 'weights', 'search', 'clustering'}:
            raise ValueError('Config cần các mục name, preprocessing, features, weights, search, clustering.')
        if not isinstance(config['name'], str) or not config['name'].strip():
            raise ValueError('name phải là tên cấu hình khác rỗng.')
        prep = config['preprocessing']
        if set(prep) != {'white_threshold', 'close_kernel'}:
            raise ValueError('preprocessing cần white_threshold và close_kernel.')
        positive_integer(prep['white_threshold'], 'white_threshold')
        positive_integer(prep['close_kernel'], 'close_kernel')
        if prep['white_threshold'] > 255 or prep['close_kernel'] % 2 != 1 or prep['close_kernel'] > 63:
            raise ValueError('Ngưỡng trắng cần thuộc 1–255; kernel cần lẻ, thuộc 1–63.')
        features = config['features']
        expected = {'gch': {'hsv_bins'}, 'rch': {'hsv_bins', 'regions'},
                    'tp': {'slices'}, 'lbp': {'lower_fraction'}}
        if set(features) != set(FEATURE_NAMES):
            raise ValueError('features cần đủ gch, rch, tp, lbp.')
        for name, keys in expected.items():
            if set(features[name]) != keys:
                raise ValueError(f'Tham số {name} cần đúng các trường: {sorted(keys)}.')
        check_bins(features['gch']['hsv_bins'], 'gch.hsv_bins')
        check_bins(features['rch']['hsv_bins'], 'rch.hsv_bins')
        positive_integer(features['rch']['regions'], 'rch.regions')
        positive_integer(features['tp']['slices'], 'tp.slices')
        if features['rch']['regions'] > 32 or features['tp']['slices'] > 640:
            raise ValueError('RCH tối đa 32 vùng; TP tối đa 640 lát. Chai thực tế cũng cần đủ chiều cao.')
        fraction = features['lbp']['lower_fraction']
        if not isinstance(fraction, list) or len(fraction) != 2:
            raise ValueError('lbp.lower_fraction cần [tử số, mẫu số], ví dụ [2, 3].')
        for value in fraction:
            positive_integer(value, 'lbp.lower_fraction')
        if fraction[0] > fraction[1]:
            raise ValueError('Phần dưới lấy LBP phải thuộc (0, 1].')
        weights = config['weights']
        if set(weights) != set(FEATURE_NAMES):
            raise ValueError('weights cần đủ bốn đặc trưng.')
        for name, value in weights.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'Trọng số {name} phải hữu hạn và lớn hơn 0.')
        if not math.isclose(sum(weights.values()), 1, abs_tol=1e-9):
            raise ValueError('Tổng bốn trọng số trong config.json phải bằng 1.')
        if set(config['search']) != {'top_k'}:
            raise ValueError('search cần trường top_k.')
        positive_integer(config['search']['top_k'], 'search.top_k')
        if config['search']['top_k'] > 20:
            raise ValueError('top_k của giao diện cần thuộc 1–20.')
        clustering = config['clustering']
        if set(clustering) != set(DEFAULT_CLUSTERING):
            raise ValueError('clustering cần enabled, n_clusters, minimum_candidates, max_iter, seed.')
        if type(clustering['enabled']) is not bool:
            raise ValueError('clustering.enabled phải là true hoặc false.')
        for key in ('n_clusters', 'minimum_candidates', 'max_iter'):
            positive_integer(clustering[key], f'clustering.{key}')
        seed = clustering['seed']
        if type(seed) is not int or seed < 0:
            raise ValueError('clustering.seed cần một số nguyên không âm.')
    except (KeyError, TypeError) as error:
        raise ValueError('Cấu trúc config.json không hợp lệ; xem mẫu trong README.md.') from error
    return config


def load_config(path=CONFIG_PATH):
    """Mỗi lần gọi đều đọc lại JSON, hỗ trợ cả khởi động lại lẫn Streamlit rerun."""
    try:
        config = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as error:
        raise ValueError(f'Không đọc được cấu hình {path}: {error}') from error
    return validate_config(config)


def feature_dimensions(config):
    features = config['features']
    return {'gch': math.prod(features['gch']['hsv_bins']),
            'rch': math.prod(features['rch']['hsv_bins']) * features['rch']['regions'],
            'tp': features['tp']['slices'], 'lbp': 256}


def config_key(config):
    """Khóa cho cache/widget giao diện; đổi bất kỳ tham số nào cũng được nhận ra."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode('utf-8')).hexdigest()[:16]
