import urllib.request
import sys

print("Python Version:", sys.version)

try:
    print("Testing Google connection...")
    response = urllib.request.urlopen("https://www.google.com", timeout=5)
    print("Google connection: SUCCESS, Status Code:", response.getcode())
except Exception as e:
    print(f"Google connection: FAILED ({e})")

try:
    print("Testing Hugging Face connection...")
    response = urllib.request.urlopen("https://huggingface.co", timeout=5)
    print("Hugging Face connection: SUCCESS, Status Code:", response.getcode())
except Exception as e:
    print(f"Hugging Face connection: FAILED ({e})")
