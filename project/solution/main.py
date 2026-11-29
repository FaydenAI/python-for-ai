from check import accuracy, answer, baseline, load_reviews, plot_mistakes, surest_mistakes
from config import BATCH_SIZE, MODEL, SPLIT
from hub import claimed_accuracy, model_info
from model import load


def main():
    claim = claimed_accuracy(model_info(MODEL), SPLIT)
    tokenizer, model = load(MODEL)
    reviews = answer(load_reviews(), tokenizer, model, BATCH_SIZE)
    wrong = reviews[reviews["predicted"] != reviews["truth"]]

    print(MODEL)
    print(f"sentences        {len(reviews)}")
    print(f"card's claim     {claim:.4f}")
    print(f"our accuracy     {accuracy(reviews):.4f}")
    print(f"baseline         {baseline(reviews):.4f}")
    print(f"wrong answers    {len(wrong)}")
    print(f"sure and wrong   {(wrong['chance'] > 0.9).sum()}")
    print()
    print("Its surest mistakes:")
    for _, row in surest_mistakes(reviews).iterrows():
        print(f"  {row['predicted']:8} {row['chance']:.3f}  {row['sentence']}")

    plot_mistakes(reviews, "mistakes.png")
    print()
    print("Saved mistakes.png")


if __name__ == "__main__":
    main()
