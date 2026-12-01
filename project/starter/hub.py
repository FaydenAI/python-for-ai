import requests

from config import MODEL, SPLIT

api = "https://huggingface.co/api"


def model_info(name):
    url = api + "/models/" + name
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.json()


def facts(info):
    # TODO(step 1.2): add the licence and the downloads, the way the task is read
    return {
        "task": info["pipeline_tag"],
    }


def claimed_accuracy(info, split):
    """The accuracy the model's card reports on one split of its data, or None."""
    results = info["cardData"]["model-index"][0]["results"]
    # TODO(step 1.3): find the result whose dataset is on `split`, and return its accuracy
    raise NotImplementedError("step 1.3")


def main():
    info = model_info(MODEL)
    print(MODEL)
    print(facts(info))
    for split in (SPLIT, "train"):
        print(f"accuracy on {split}:", claimed_accuracy(info, split))


if __name__ == "__main__":
    main()
