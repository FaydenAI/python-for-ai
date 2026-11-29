MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# The data the model's card reports its accuracy on: GLUE's SST-2, movie review sentences.
DATASET = "nyu-mll/glue"
TASK = "sst2"
SPLIT = "validation"

BATCH_SIZE = 32

TRY = ["I loved this film", "What a waste of a great cast.", "the cat ran"]
