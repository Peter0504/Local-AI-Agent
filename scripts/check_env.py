"""Verify the dev environment. Run: python scripts/check_env.py"""
import importlib
import platform
import sys

print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({platform.machine()})")
ok = True
for mod, why in [("mss", "screenshot"), ("PIL", "images"), ("numpy", "arrays"), ("cv2", "image ops"),
                 ("yaml", "config"), ("pyautogui", "mouse/keyboard"), ("pynput", "unicode typing"),
                 ("rapidocr", "OCR"), ("onnxruntime", "OCR runtime"), ("langchain_ollama", "local model"),
                 ("easyocr", "OCR, comparison only"), ("paddleocr", "OCR, comparison only")]:
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod:<10} {getattr(m, '__version__', '')}  ({why})")
    except Exception as e:
        optional = mod in ("easyocr", "paddleocr")
        ok &= optional
        print(f"  {'--  ' if optional else 'FAIL'} {mod:<10} {type(e).__name__}: {e}  ({why})")

try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  GPU: {p.name} {p.total_memory / 2**30:.1f} GB (NFR-101 needs >= 8 GB for week 2)")
    else:
        print("  GPU: none (CPU only) - fine for week 1")
except Exception:
    pass

try:
    import mss
    with (getattr(mss, "MSS", None) or mss.mss)() as s:
        print("  monitors:", s.monitors[1:])
    import pyautogui
    print("  pyautogui logical size:", tuple(pyautogui.size()))
except Exception as e:
    ok = False
    print("  display check FAILED:", e)
    if platform.system() == "Darwin":
        print("  -> macOS: grant Screen Recording + Accessibility to your terminal/IDE, then restart it.")
    elif platform.system() == "Linux":
        print("  -> Linux: need an X11 session (Wayland blocks synthetic input); check $DISPLAY.")

sys.exit(0 if ok else 1)
