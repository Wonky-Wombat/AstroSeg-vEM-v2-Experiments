"""
Histogram matching for stitching consistency
- vectorized CDF mapping (no per-pixel loop)
- multiprocessing (worker 수는 --workers로 직접 지정, default=1)
- shared reference CDF across workers
"""

import os
import argparse
import signal
import numpy as np
import cv2
from glob import glob
from tifffile import imread, imwrite
from multiprocessing import Pool
import multiprocessing as mp
from functools import partial
from tqdm import tqdm


# ── Padding helpers ──────────────────────────────────────────────────────────

def get_padding_mask(img: np.ndarray, constant_values=(0,)) -> np.ndarray:
    """
    이미지 테두리(border)와 연결된 constant-value 영역(예: black padding=0,
    white padding=255)을 padding으로 간주해 bool mask(padding=True)로 반환.
    constant_values에 여러 값을 주면 각각에 대해 border-connected 영역을
    구해 union으로 합친다.
    """
    padding_mask = np.zeros(img.shape, dtype=bool)

    for value in constant_values:
        value_mask = (img == value).astype(np.uint8)
        if not value_mask.any():
            del value_mask
            continue

        num_labels, labels = cv2.connectedComponents(value_mask, connectivity=4)
        del value_mask
        if num_labels <= 1:
            del labels
            continue

        border_label_ids = np.unique(np.concatenate([
            labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1],
        ]))
        border_label_ids = border_label_ids[border_label_ids != 0]
        if border_label_ids.size == 0:
            del labels
            continue

        is_border_label = np.zeros(num_labels, dtype=bool)
        is_border_label[border_label_ids] = True
        padding_mask |= is_border_label[labels]
        del labels, is_border_label

    return padding_mask


def get_background_mask(img: np.ndarray, ignore_constant_background: bool,
                        constant_values=(0,)) -> np.ndarray:
    """
    ignore_constant_background=True일 때만 get_padding_mask를 계산해 반환하고,
    False면 None을 반환 (마스킹 없음). ref/mean/source 계산 모두 이 함수를 통해
    동일한 방식으로 마스크를 얻는다.
    constant_values: border-connected padding으로 취급할 픽셀값들
    (예: black padding만이면 (0,), black+white padding이면 (0, 255)).
    """
    if not ignore_constant_background:
        return None
    return get_padding_mask(img, constant_values=constant_values)

def compute_cdf(img: np.ndarray, bins: int = 1024, mask: np.ndarray = None):
    """
    Return (cdf, bin_edges). cdf is normalized to [0, 1].
    mask가 주어지면 mask=True(padding)인 픽셀은 히스토그램 계산에서 제외.
    """
    dtype_info = np.iinfo(img.dtype)
    lo, hi = int(dtype_info.min), int(dtype_info.max) + 1
    bin_edges = np.linspace(lo, hi, bins + 1)

    include_mask = None if mask is None else (~mask).astype(np.uint8)
    hist = cv2.calcHist([img], [0], include_mask, [bins], [lo, hi]).ravel()

    cdf = np.cumsum(hist.astype(np.float64))
    cdf /= cdf[-1]
    return cdf, bin_edges


def compute_reference_cdf(tiffs: list[str], bins: int = 1024,
                          ignore_constant_background: bool = False,
                          constant_values=(0,)):
    """Mean CDF over all tiff paths. ignore_constant_background=True면
    각 tiff별 border-connected constant 영역(padding)을 제외하고 계산."""
    cdfs = []
    for path in tiffs:
        img = imread(path)
        mask = get_background_mask(img, ignore_constant_background, constant_values)
        cdf, _ = compute_cdf(img, bins, mask=mask)
        cdfs.append(cdf)
    return np.mean(cdfs, axis=0)


# ── Core matching (vectorized) ────────────────────────────────────────────────

def match_cdf_vectorized(img: np.ndarray,
                         ref_cdf: np.ndarray,
                         bin_edges: np.ndarray,
                         padding_mask: np.ndarray = None) -> np.ndarray:
    """
    Vectorized histogram matching.
    bin_edges has length bins+1; centers = bin_edges[:-1].
    padding_mask가 주어지면 해당 픽셀은 CDF 계산에서 제외되고,
    출력에서도 원본 값(0) 그대로 유지됨.
    """
    src_cdf, src_edges = compute_cdf(img, len(ref_cdf), mask=padding_mask)

    # For each source CDF value, find the bin in the reference CDF
    # then map back to pixel value via ref bin_edges.
    # mapping은 bins 크기(작음)이므로, 여기서 미리 img.dtype으로 캐스팅해두면
    # 아래 mapping[idx] 인덱싱 결과가 처음부터 img.dtype으로 생성되어
    # 이미지 크기의 float64 임시 배열(가장 큰 메모리 사용처)을 피할 수 있음.
    mapping = np.interp(src_cdf, ref_cdf, bin_edges[:-1]).astype(img.dtype)
    del src_cdf

    # Map each pixel: find its source bin, then look up the mapping
    # np.searchsorted on sorted src_edges → O(n log k) but fully vectorized
    # ravel(): 가능하면 view 사용 (flatten은 항상 copy)
    # idx는 bins(작은 수) 범위만 표현하면 되므로 int32로 축소해 메모리 절반으로.
    idx = np.searchsorted(src_edges[:-1], img.ravel(), side='right').astype(np.int32, copy=False)
    idx -= 1
    np.clip(idx, 0, len(mapping) - 1, out=idx)
    del src_edges

    out = mapping[idx].reshape(img.shape)  # 이미 img.dtype이라 추가 astype/copy 불필요
    del idx, mapping

    if padding_mask is not None:
        out[padding_mask] = img[padding_mask]  # padding은 원본(0) 유지

    return out


# ── Worker (top-level for pickling) ──────────────────────────────────────────

def _process_one(path: str,
                 output_dir: str,
                 ref_cdf: np.ndarray,
                 bin_edges: np.ndarray,
                 ignore_constant_background: bool = False,
                 constant_values=(0,)) -> str:
    img = imread(path)
    padding_mask = get_background_mask(img, ignore_constant_background, constant_values)
    out = match_cdf_vectorized(img, ref_cdf, bin_edges, padding_mask=padding_mask)
    del img, padding_mask  # imwrite 전에 더 이상 필요 없는 큰 배열 해제
    fname = os.path.basename(path)
    imwrite(os.path.join(output_dir, fname), out)
    return fname


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(args.output, exist_ok=True)

    tiffs = sorted(glob(os.path.join(args.input, "*.tif")) +
                   glob(os.path.join(args.input, "*.tiff")))

    if not tiffs:
        print("[ERROR] tiff 없음")
        return

    # ── Step 1: reference CDF ──
    if args.ref:
        print(f"[1/2] reference CDF 계산 중... ({args.ref})")
        ref_img = imread(args.ref)
        ref_mask = get_background_mask(ref_img, args.ignore_constant_background,
                                        args.padding_values)
        ref_cdf, bin_edges = compute_cdf(ref_img, args.bins, mask=ref_mask)
    else:
        print("[1/2] reference CDF 계산 중... (mean)")
        # compute bin_edges from first image (consistent range)
        first = imread(tiffs[0])
        _, bin_edges = compute_cdf(first, args.bins, mask=None)
        ref_cdf = compute_reference_cdf(tiffs, args.bins, args.ignore_constant_background,
                                         args.padding_values)

    # ── Step 2: 병렬 매칭 (worker 수는 --workers로 직접 지정, default=1) ──
    n_workers = args.workers
    print(f"[2/2] histogram matching 적용 중... (workers={n_workers})")

    worker_fn = partial(_process_one,
                        output_dir=args.output,
                        ref_cdf=ref_cdf,
                        bin_edges=bin_edges,
                        ignore_constant_background=args.ignore_constant_background,
                        constant_values=args.padding_values)

    # worker 프로세스는 SIGINT를 무시하게 하고, 메인 프로세스에서만 Ctrl+C를 받아
    # pool.terminate()로 확실히 종료시킨다.
    pool = Pool(processes=n_workers, initializer=_ignore_sigint)
    try:
        async_results = [pool.apply_async(worker_fn, (path,)) for path in tiffs]
        pool.close()

        with tqdm(total=len(tiffs), unit="img", desc=os.path.basename(args.output)) as pbar:
            for r in async_results:
                while True:
                    try:
                        fname = r.get(timeout=1)
                        break
                    except mp.TimeoutError:
                        continue  # 1초마다 깨어나 Ctrl+C를 확인할 기회를 줌
                pbar.set_postfix_str(fname)
                pbar.update(1)
    except KeyboardInterrupt:
        print("\n[중단] Ctrl+C 감지, worker 프로세스 강제 종료 중...")
        pool.terminate()
        pool.join()
        raise
    else:
        pool.join()

    print(f"\n완료 → {args.output}")


def _ignore_sigint():
    """Pool worker 초기화 시 SIGINT를 무시하도록 설정 (메인 프로세스만 Ctrl+C 처리)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Histogram matching — CPU optimized"
    )
    parser.add_argument("--input",   required=True,  help="입력 tiff 폴더")
    parser.add_argument("--output",  required=True,  help="출력 폴더")
    parser.add_argument("--bins",    type=int, default=1024)
    parser.add_argument("--ref",     default=None,   help="reference tiff 경로")
    parser.add_argument("--workers", type=int, default=1,
                        help="병렬 워커 수 (default: 1)")
    parser.add_argument("--ignore_constant_background", action="store_true",
                        help="border-connected constant-value(padding) 영역을 "
                             "CDF 계산/매칭에서 제외 (default: False)")
    parser.add_argument("--padding_values", type=int, nargs="+", default=[0],
                        help="padding으로 취급할 픽셀값 목록 (default: 0). "
                             "black+white padding이 함께 있으면: 0 255")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
