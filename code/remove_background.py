from pathlib import Path
import argparse
import sys

import cv2
import numpy as np

from preprocessor import preprocess_image
from cbir_config import IMAGES_DIR, PROJECT_DIR, load_config

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def apply_mask(image_bgr, mask, background='transparent'):
    foreground = mask > 0
    if background == 'transparent':
        result = np.zeros((*mask.shape, 4), dtype=np.uint8)
        result[:, :, :3][foreground] = image_bgr[foreground]
        result[:, :, 3] = foreground.astype(np.uint8) * 255
        return result
    result = np.full_like(image_bgr, 0 if background == 'black' else 255)
    result[foreground] = image_bgr[foreground]
    return result


def default_output_dir():
    base = PROJECT_DIR / 'wine_images_no_background'
    candidate = base
    index = 2
    while candidate.exists():
        candidate = base.with_name(f'{base.name}_{index}')
        index += 1
    return candidate


def export_images(image_dir, output_dir, background='transparent', overwrite=False):
    image_dir, output_dir = Path(image_dir).resolve(), Path(output_dir).resolve()
    config = load_config()
    images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    for index, image_path in enumerate(images, 1):
        output_path = output_dir / image_path.relative_to(image_dir).with_suffix('.png')
        if output_path.exists() and not overwrite:
            raise FileExistsError(f'Kết quả đã tồn tại: {output_path}. Dùng --overwrite nếu muốn ghi lại.')
        prepared = preprocess_image(image_path, config=config)
        result = apply_mask(prepared['image_bgr'], prepared['mask'], background)
        _, encoded = cv2.imencode('.png', result, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(encoded.tobytes())
        if index % 100 == 0 or index == len(images):
            print(f'Đã tách nền {index}/{len(images)} ảnh.', flush=True)
    return {'image_count': len(images), 'output_dir': str(output_dir)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, default=IMAGES_DIR)
    parser.add_argument('--output-dir', type=Path, help='Mặc định tự tạo wine_images_no_background hoặc thư mục có số thứ tự.')
    parser.add_argument('--background', choices=('transparent', 'black', 'white'), default='transparent')
    parser.add_argument('--overwrite', action='store_true', help='Cho phép ghi lại các file kết quả đã có.')
    args = parser.parse_args(argv)
    try:
        result = export_images(args.image_dir, args.output_dir or default_output_dir(), args.background, args.overwrite)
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
