"""Đọc ảnh, dùng đúng tiền xử lý của dự án và tự lưu ảnh đã tách nền.

Chạy tại thư mục dự án: python code/remove_background.py
Hoặc nhấp đúp tach_nen_anh.bat. Không cần tạo thư mục mặt nạ trước.
"""
from pathlib import Path
import argparse
import json
import sys

import cv2
import numpy as np

# Import trực tiếp để luôn dùng cùng thuật toán, tham số và cách đọc ảnh.
from preprocessor import preprocess_image
from cbir_config import IMAGES_DIR, PROJECT_DIR, load_config

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def read_image(path, flags):
    """Đọc được đường dẫn Unicode trên Windows."""
    path = Path(path)
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f'Không đọc được ảnh: {path}')
    return image


def apply_mask(image_bgr, mask, background='transparent'):
    """Giữ màu pixel trong chai, thay nền theo mặt nạ 0/1 hoặc 0/255."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError('Ảnh đầu vào phải là ảnh BGR uint8, ba kênh.')
    if mask.ndim != 2 or mask.shape != image_bgr.shape[:2]:
        raise ValueError('Mặt nạ phải có cùng chiều rộng, chiều cao với ảnh.')
    values = set(np.unique(mask).tolist())
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError('Mặt nạ phải nhị phân 0/1 hoặc 0/255; không tự phân ngưỡng lại.')
    foreground = mask > 0
    if not foreground.any():
        raise ValueError('Mặt nạ không chứa pixel đối tượng.')
    if background == 'transparent':
        result = np.zeros((*mask.shape, 4), dtype=np.uint8)  # BGRA
        result[:, :, :3][foreground] = image_bgr[foreground]
        result[:, :, 3] = foreground.astype(np.uint8) * 255
    elif background in ('black', 'white'):
        result = np.full_like(image_bgr, 0 if background == 'black' else 255)
        result[foreground] = image_bgr[foreground]
    else:
        raise ValueError('background phải là transparent, black hoặc white.')
    return result


def verify_result(path, image, mask, background):
    """Đọc lại PNG để kiểm tra alpha và màu đối tượng sau khi lưu."""
    saved = read_image(path, cv2.IMREAD_UNCHANGED)
    fg = mask > 0
    channels = 4 if background == 'transparent' else 3
    if saved.shape != (*mask.shape, channels):
        raise ValueError(f'Kích thước hoặc số kênh đầu ra bị sai: {path}')
    if not np.array_equal(saved[:, :, :3][fg], image[fg]):
        raise ValueError(f'Màu trong vùng chai bị thay đổi: {path}')
    if background == 'transparent':
        correct_background = np.array_equal(saved[:, :, 3], fg.astype(np.uint8) * 255)
        correct_background &= bool(np.all(saved[:, :, :3][~fg] == 0))
    else:
        correct_background = bool(np.all(saved[~fg] == (0 if background == 'black' else 255)))
    if not correct_background:
        raise ValueError(f'Nền đầu ra không khớp mặt nạ: {path}')


def default_output_dir():
    """Mỗi lần chạy tạo một thư mục mới, không cần người dùng đổi tên."""
    base = PROJECT_DIR / 'wine_images_no_background'
    candidate = base
    index = 2
    while candidate.exists():
        candidate = base.with_name(f'{base.name}_{index}')
        index += 1
    return candidate


def export_images(image_dir, output_dir, background='transparent', overwrite=False, verify=False):
    image_dir, output_dir = (Path(p).resolve() for p in (image_dir, output_dir))
    if not image_dir.is_dir():
        raise ValueError(f'Thư mục ảnh không tồn tại: {image_dir}')
    if output_dir.is_relative_to(image_dir):
        raise ValueError('Thư mục kết quả phải nằm ngoài thư mục ảnh đầu vào.')
    config = load_config()  # Chính config.json mà ứng dụng đang sử dụng.
    images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f'Không có ảnh trong {image_dir}')
    jobs = []
    destinations = set()
    for image_path in images:
        relative = image_path.relative_to(image_dir).with_suffix('.png')
        output_path = output_dir / relative
        resolved_output = output_path.resolve()
        if not resolved_output.is_relative_to(output_dir) or resolved_output in destinations:
            raise ValueError(f'Đường dẫn kết quả không hợp lệ hoặc trùng tên: {output_path}')
        if output_path.exists() and not overwrite:
            raise FileExistsError(f'Kết quả đã tồn tại: {output_path}. Dùng --overwrite nếu muốn ghi lại.')
        destinations.add(resolved_output)
        jobs.append((image_path, output_path))
    report_path = output_dir / 'manifest.json'
    if report_path.exists() and not overwrite:
        raise FileExistsError(f'Báo cáo đã tồn tại: {report_path}')

    records = []
    for index, (image_path, output_path) in enumerate(jobs, 1):
        # Hàm này đọc ảnh và gọi segment_bottle từ chính preprocessor.py.
        # Không chép lại Flood Fill, phép đóng hoặc cách chọn thành phần.
        prepared = preprocess_image(image_path, config=config)
        image, mask = prepared['image_bgr'], prepared['mask']
        result = apply_mask(image, mask, background)
        success, encoded = cv2.imencode('.png', result, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if not success:
            raise ValueError(f'Không mã hóa được PNG: {output_path}')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(encoded.tobytes())
        if verify:
            verify_result(output_path, image, mask, background)
        records.append({'image': str(image_path), 'output': str(output_path),
                        'width': image.shape[1], 'height': image.shape[0],
                        'foreground_pixels': int(np.count_nonzero(mask)), 'bbox': list(prepared['bbox'])})
        if index % 100 == 0 or index == len(jobs):
            print(f'Đã tách nền {index}/{len(jobs)} ảnh.', flush=True)
    summary = {'image_count': len(records), 'background': background, 'verified_after_save': verify,
               'image_dir': str(image_dir), 'output_dir': str(output_dir),
               'preprocessing_function': 'preprocessor.preprocess_image',
               'preprocessing_config': config['preprocessing'],
               'mask_rule': '0 = nền; 1 = đối tượng', 'images': records}
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, default=IMAGES_DIR)
    parser.add_argument('--output-dir', type=Path, help='Mặc định tự tạo wine_images_no_background hoặc thư mục có số thứ tự.')
    parser.add_argument('--background', choices=('transparent', 'black', 'white'), default='transparent')
    parser.add_argument('--overwrite', action='store_true', help='Cho phép ghi lại các file kết quả đã có.')
    parser.add_argument('--verify', action='store_true', help='Đọc lại từng PNG và kiểm tra mặt nạ, màu, kích thước.')
    args = parser.parse_args(argv)
    try:
        result = export_images(args.image_dir, args.output_dir or default_output_dir(), args.background, args.overwrite, args.verify)
    except (OSError, ValueError, cv2.error) as error:
        print(f'Lỗi: {error}', file=sys.stderr)
        return 1
    print(f'Đã lưu {result["image_count"]} ảnh tại: {result["output_dir"]}')
    return 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
