import requests

from config import MODEL, SPLIT

api = "https://huggingface.co/api"


def model_info(name):
    url = api + "/models/" + name
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.json()


def facts(info):
    return {
        "task": info["pipeline_tag"],
        "license": info["cardData"]["license"],
        "downloads": info["downloads"],
    }


def claimed_accuracy(info, split):
    """The accuracy the model's card reports on one split of its data, or None."""
    for result in info["cardData"]["model-index"][0]["results"]:
        if result["dataset"]["split"] == split:
            for metric in result["metrics"]:
                if metric["type"] == "accuracy":
                    return metric["value"]
    return None


def main():
    info = model_info(MODEL)
    print(MODEL)
    print(facts(info))
    for split in (SPLIT, "train"):
        print(f"accuracy on {split}:", claimed_accuracy(info, split))


if __name__ == "__main__":
    main()
