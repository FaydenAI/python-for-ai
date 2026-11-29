import requests

API = "https://huggingface.co/api/models/"


def fetch(name):
    """The Hub's answer about one model, as a dict."""
    r = requests.get(API + name, timeout=10)
    # A misspelled name gets a 401. Stop here, rather than later with a KeyError.
    r.raise_for_status()
    return r.json()


def license_of(info):
    return info["cardData"]["license"]
