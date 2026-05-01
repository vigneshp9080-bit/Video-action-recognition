# test_request.py
import requests, sys

URL = "http://127.0.0.1:5000/predict/image"
IMG = r"C:\Users\Vicky\OneDrive\Desktop\video action re\dataset\val\happy\happy2.jpg"

try:
    with open(IMG, "rb") as f:
        r = requests.post(URL, files={"file": f}, timeout=30)
    print("STATUS:", r.status_code)
    print("HEADERS:", r.headers.get("content-type"))
    print("RESPONSE TEXT:", r.text)
except Exception as e:
    print("ERROR:", e)
    sys.exit(1)
