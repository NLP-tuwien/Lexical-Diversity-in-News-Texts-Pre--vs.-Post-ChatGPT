import stanza
from pathlib import Path
import re

#stanza.download("en")
#stanza.download("es")

def clean_and_join(input_path, cleaned_path):
    keep = []
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            s = re.sub(r"^\d+\s+", "", s)       # delete ID from LCC
            s = re.sub(r"http\S+", "", s)       # delete URL
            s = re.sub(r"\S+@\S+", "", s)       # delete emails
            s = re.sub(r"\s+", " ", s).strip()  # normalize spaces
            if len(s.split()) < 4:              # keep only sentences with 4+ words
                continue
            keep.append(s)
    with open(cleaned_path, "w", encoding="utf-8") as out:
        out.write("\n".join(keep))
    print(f"Cleaned file saved in {cleaned_path}")

def process_file(lang, input_path, output_path):
    nlp = stanza.Pipeline(lang=lang, processors="tokenize,lemma,pos")

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    doc = nlp(text)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stanza.utils.conll.write_doc2conll(doc, str(out_path))

    print(f"CoNLL-U file created ({out_path})")

clean_and_join("eng_news_2016_10K/eng_news_2016_10K-sentences.txt", "en_pre_clean.txt")
process_file("en", "en_pre_clean.txt", "en_pre.conllu")
