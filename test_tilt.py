"""Quick test of the TILT implementation on the test images.

Run from the repository root, e.g.:
    python test_tilt.py                          # all predefined examples
    python test_tilt.py --image pisa             # one image by name
    python test_tilt.py --image pisa --select    # pick ROI with mouse
    python test_tilt.py --file img.jpg --select  # any image, pick ROI
    python test_tilt.py --show                   # display with matplotlib
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tilt import TILT

IMG_DIR = Path(__file__).parent / "test_images"

EXAMPLES = {
    "window1": {
        "image": "window1.jpg",
        "mode": "affine",
        "initial_points": np.array([[15, 146], [7, 128]], dtype=float),
    },
    "pisa": {
        "image": "pisa.jpg",
        "mode": "affine",
        "initial_points": np.array([[135, 303], [75, 583]], dtype=float),
    },
    "building1": {
        "image": "building1.jpg",
        "mode": "homography",
        "initial_points": np.array([[630, 795], [295, 498]], dtype=float),
    },
    "building2": {
        "image": "building2.jpg",
        "mode": "homography",
        "initial_points": np.array([[172, 442], [175, 305]], dtype=float),
    },
    "chessboard": {
        "image": "chessboard.jpg",
        "mode": "homography",
        "initial_points": np.array([[422, 5188], [2192, 3676]], dtype=float),
    },
    "cat": {
        "image": "cat.jpg",
        "mode": "affine",
        "initial_points": np.array([[265, 4623], [658, 2967]], dtype=float),
    },
}


def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def select_roi(img: np.ndarray) -> np.ndarray:
    _patches = patches

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)
    ax.set_title("Click top-left then bottom-right corner of ROI\n(close window or press Enter when done)")
    ax.axis("off")
    plt.tight_layout()

    clicked: list[tuple[float, float]] = []
    current_rect: list = []

    def on_click(event):
        if event.inaxes != ax or event.button != 1:
            return
        x, y = event.xdata, event.ydata
        clicked.append((x, y))
        ax.plot(x, y, "rx", markersize=10, markeredgewidth=2)
        if len(clicked) == 2:
            x0 = min(clicked[0][0], clicked[1][0])
            x1 = max(clicked[0][0], clicked[1][0])
            y0 = min(clicked[0][1], clicked[1][1])
            y1 = max(clicked[0][1], clicked[1][1])
            for p in current_rect:
                p.remove()
            current_rect.clear()
            rect = _patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=2, edgecolor="red", facecolor="none"
            )
            current_rect.append(rect)
            ax.add_patch(rect)
            ax.set_title(f"ROI: x=[{x0:.0f}, {x1:.0f}]  y=[{y0:.0f}, {y1:.0f}]\nClose window to confirm")
        fig.canvas.draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()

    if len(clicked) < 2:
        sys.exit("Need exactly 2 clicks to define ROI.")

    x0, y0 = clicked[0]
    x1, y1 = clicked[1]

    x_left  = min(x0, x1) + 1
    x_right = max(x0, x1) + 1
    y_top   = min(y0, y1) + 1
    y_bot   = max(y0, y1) + 1
    return np.array([[x_left, x_right], [y_top, y_bot]], dtype=float)


def run_example(name: str, cfg: dict, show: bool, save_dir: Path | None) -> dict:
    img_path = Path(cfg["image"]) if cfg.get("_custom_path") else IMG_DIR / cfg["image"]
    img = load_image(img_path)
    print(f"\n{'='*60}")
    print(f"Image : {img_path.name}  ({img.shape[1]}×{img.shape[0]} px)")
    print(f"Mode  : {cfg['mode']}")
    pts = cfg["initial_points"]
    print(f"ROI   : x=[{pts[0,0]:.0f},{pts[0,1]:.0f}]  y=[{pts[1,0]:.0f},{pts[1,1]:.0f}]")

    save_path = str(save_dir / name) if save_dir else None

    common = dict(display_inter=0, pyramid_maxlevel=1, blur_sigma=2, blur_neighbor=2)
    t0 = time.time()
    result = TILT(img, cfg["mode"], cfg["initial_points"], save_path=save_path, **common)
    elapsed = time.time() - t0

    Dotau, A, E, f, _, _, error_sign = result[:7]
    rank_A = np.linalg.matrix_rank(A)
    sparsity_E = np.mean(np.abs(E) < 1e-4)

    print(f"Time  : {elapsed:.1f}s")
    print(f"f     : {f:.6f}")
    print(f"rank(A): {rank_A}   ||E||_0 sparsity: {sparsity_E:.1%}")
    print(f"error_sign: {error_sign}  (0=ok, 1=trivial solution)")
    if save_path:
        print(f"Saved → {save_path}/")

    if show and plt is not None:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle(f"{name}  [{cfg['mode']}]  f={f:.4f}  rank(A)={rank_A}")
        axes[0].imshow(Dotau, cmap="gray" if Dotau.ndim == 2 else None)
        axes[0].set_title("Dotau (aligned)")
        axes[1].imshow(A, cmap="gray")
        axes[1].set_title("A (low-rank)")
        axes[2].imshow(np.abs(E), cmap="hot")
        axes[2].set_title("|E| (sparse errors)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.show()
    elif show:
        print("(matplotlib not available — skip display)")

    return {"name": name, "f": f, "rank_A": rank_A, "error_sign": error_sign, "time": elapsed}


def main():
    parser = argparse.ArgumentParser(description="Test TILT Python implementation")
    parser.add_argument("--image", choices=list(EXAMPLES), help="Run a predefined example by name")
    parser.add_argument("--file", metavar="PATH", help="Path to any image file")
    parser.add_argument("--select", action="store_true", help="Pick ROI interactively with mouse")
    parser.add_argument("--mode", default=None, choices=["affine", "homography", "euclidean"],
                        help="override TILT mode (default: each example's own mode, else affine)")
    parser.add_argument("--show", action="store_true", help="Show results with matplotlib")
    parser.add_argument("--save", metavar="DIR", help="Save results to DIR (default: no save)")
    args = parser.parse_args()

    save_dir = Path(args.save) if args.save else None

    if args.select:
        if args.file:
            img_path = Path(args.file)
            name = img_path.stem
        elif args.image:
            img_path = IMG_DIR / EXAMPLES[args.image]["image"]
            name = args.image
        else:
            parser.error("--select requires --image or --file")

        img = load_image(img_path)
        print(f"Select ROI on {img_path.name}  ({img.shape[1]}×{img.shape[0]} px)")
        initial_points = select_roi(img)
        pts = initial_points
        print(f"ROI   : x=[{pts[0,0]:.0f},{pts[0,1]:.0f}]  y=[{pts[1,0]:.0f},{pts[1,1]:.0f}]")

        cfg = {"image": str(img_path), "mode": args.mode or "affine", "initial_points": initial_points, "_custom_path": True}
        results = []
        try:
            r = run_example(name, cfg, show=args.show, save_dir=save_dir)
            results.append(r)
        except Exception as exc:
            print(f"\n[ERROR] {name}: {exc}")
            traceback.print_exc()
    else:
        if args.file:
            parser.error("--file requires --select")
        examples = {args.image: EXAMPLES[args.image]} if args.image else EXAMPLES
        results = []
        for name, cfg in examples.items():
            try:
                if args.mode:
                    cfg = dict(cfg, mode=args.mode)
                r = run_example(name, cfg, show=args.show, save_dir=save_dir)
                results.append(r)
            except Exception as exc:
                print(f"\n[ERROR] {name}: {exc}")
                traceback.print_exc()

    print(f"\n{'='*60}")
    print("Summary:")
    for r in results:
        status = "OK" if r["error_sign"] == 0 else "TRIVIAL"
        print(f"  {r['name']:12s}  f={r['f']:.5f}  rank={r['rank_A']}  {r['time']:.1f}s  {status}")


if __name__ == "__main__":
    main()
