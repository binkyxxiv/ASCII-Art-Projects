"""
make_art.py - record ANY art script in this folder (or its subfolders) and turn
it into MP4 + GIF.

Usage (run from this folder):
    python make_art.py                     # pick a script from a menu
    python make_art.py ascend.py           # record + convert ascend.py
    python make_art.py butterfly.py ember  # extra words are passed to the script
    python make_art.py ascend.py --gif-width 480 --trim 1.5

Every time it records, it FIRST deletes all the old frames (png/jpg) inside
that script's frames folder, so leftovers from an earlier run can never get
mixed in. Then the script writes a fresh set of frames.

Options:
    --skip-record   don't record, just re-convert the frames already there
    --gif-width N   GIF width in px (default 640)
    --gif-step N    use every Nth frame for the GIF (default 2)
    --trim S        cut the last S seconds (e.g. a dark tail)
    --no-mp4 / --no-gif
    --clean         also delete the frames after converting

Works with any .py that supports `--record` (saves PNG frames into a
`frames` folder next to the script). Results: ./output/<name>.mp4 and .gif
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SKIP = {"output", "__pycache__", "node_modules", "site-packages", "venv", "env"}
IMG = ("*.png", "*.jpg", "*.jpeg")


def find_scripts():
    found = []
    for p in sorted(HERE.rglob("*.py")):
        rel = p.relative_to(HERE)
        if p.resolve() == Path(__file__).resolve():
            continue
        if any(part in SKIP or part.startswith(".") for part in rel.parts[:-1]):
            continue
        try:
            if "--record" in p.read_text(encoding="utf-8", errors="ignore"):
                found.append(p)
        except OSError:
            pass
    return found


def choose_script():
    scripts = find_scripts()
    if not scripts:
        sys.exit(f"No scripts with --record support found in {HERE}")
    print("Art scripts found:")
    for i, p in enumerate(scripts, 1):
        print(f"  {i}. {p.relative_to(HERE)}")
    ans = input("Which one? (number) > ").strip()
    if not ans.isdigit() or not 1 <= int(ans) <= len(scripts):
        sys.exit("Not a valid choice.")
    return scripts[int(ans) - 1]


def resolve(name):
    for cand in (Path(name), HERE / name, HERE / (name + ".py")):
        if cand.is_file():
            return cand.resolve()
    for p in find_scripts():
        if name in (p.name, p.stem):
            return p
    sys.exit(f"Can't find {name} in the current folder or anywhere under {HERE}")


def clear_frames(frames_dir):
    n = 0
    if frames_dir.is_dir():
        for pattern in IMG:
            for f in frames_dir.glob(pattern):
                f.unlink()
                n += 1
    print(f"Deleted {n} old frame(s) from {frames_dir}")


def main():
    ap = argparse.ArgumentParser(description="Record an art script and make MP4 + GIF")
    ap.add_argument("script", nargs="?")
    ap.add_argument("--skip-record", action="store_true")
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--gif-step", type=int, default=2)
    ap.add_argument("--trim", type=float, default=0.0)
    ap.add_argument("--no-mp4", action="store_true")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--clean", action="store_true")
    args, extra = ap.parse_known_args()

    script = resolve(args.script) if args.script else choose_script()
    text = script.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"OUT_DIR\s*=\s*[\"']([^\"']+)[\"']", text)
    frames_dir = script.parent / (m.group(1) if m else "frames")
    m = re.search(r"FPS_RECORD\s*=\s*(\d+)", text)
    fps = int(m.group(1)) if m else 30

    name = script.stem + ("_" + "_".join(extra) if extra else "")
    if script.parent != HERE:
        name = f"{script.parent.name}_{name}"
    OUT.mkdir(exist_ok=True)

    if not args.skip_record:
        clear_frames(frames_dir)
        print(f"Recording {script.name} {' '.join(extra)} ... (a window will open and close by itself)")
        r = subprocess.run([sys.executable, str(script), "--record", *extra], cwd=script.parent)
        if r.returncode != 0:
            sys.exit(f"{script.name} exited with an error (code {r.returncode}).")

    files = sorted(f for pat in IMG for f in frames_dir.glob(pat))
    if not files:
        sys.exit(f"No frames found in {frames_dir}")
    if args.trim > 0:
        files = files[: max(1, len(files) - int(args.trim * fps))]
    print(f"{len(files)} frames at {fps} fps")

    try:
        import imageio.v2 as imageio
        from PIL import Image
    except ImportError:
        sys.exit("Missing packages. Run:  python -m pip install imageio imageio-ffmpeg pillow")

    if not args.no_mp4:
        path = OUT / f"{name}.mp4"
        with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=2) as w:
            for f in files:
                w.append_data(imageio.imread(str(f)))
        print("wrote", path)

    if not args.no_gif:
        path = OUT / f"{name}.gif"
        pick = files[:: max(1, args.gif_step)]
        w0, h0 = Image.open(pick[0]).size
        size = (args.gif_width, round(h0 * args.gif_width / w0))
        imgs = [Image.open(f).convert("RGB").resize(size, Image.LANCZOS) for f in pick]
        ms = round(1000 / fps * max(1, args.gif_step))
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0, optimize=True)
        print("wrote", path)

    if args.clean:
        clear_frames(frames_dir)


if __name__ == "__main__":
    main()
    