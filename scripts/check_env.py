"""Verify the dev environment. Run: python scripts/check_env.py"""
import importlib
import platform
import sys

print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({platform.machine()})")
ok = True
for mod, why in [("mss", "screenshot"), ("PIL", "images"), ("numpy", "arrays"), ("cv2", "image ops"),
                 ("yaml", "config"), ("pyautogui", "mouse/keyboard"), ("pynput", "unicode typing"),
                 ("rapidocr", "OCR"), ("onnxruntime", "OCR runtime"), ("langchain_ollama", "local model")]:
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod:<10} {getattr(m, '__version__', '')}  ({why})")
    except Exception as e:
        ok = False
        print(f"  FAIL {mod:<10} {type(e).__name__}: {e}  ({why})")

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
