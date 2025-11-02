import re
import time
import nltk
import stanza
from pathlib import Path
from nltk.corpus import stopwords

# ============================================
# PREPROCESSING FUNCTIONS

def _preprocess_line(line, stop_words):
    """Clean and normalize a single line of text."""
    s = line.strip()
    if not s:
        return None
    s = re.sub(r"^\d+\s+", "", s)  # remove IDs
    s = re.sub(r"http\S+|www\S+", "", s)  # remove URLs
    s = re.sub(r"\S+@\S+", "", s)  # remove emails
    s = s.lower()  # lowercase
    s = re.sub(r"[^a-záéíóúüñ\s]", "", s)  # keep alphabetic characters only
    s = re.sub(r"\s+", " ", s).strip()  # normalize spaces
    s = " ".join(w for w in s.split() if w not in stop_words)  # remove stopwords
    if len(s.split()) < 4:  # minimum sentence length
        return None
    return s


def clean_lines(input_path, cleaned_path, lang):
    """Read raw file, preprocess lines, and save cleaned output."""
    keep = []
    stop_lang = "spanish" if lang == "es" else "english"

    try:
        stop_words = set(stopwords.words(stop_lang))
    except LookupError:
        nltk.download("stopwords")
        stop_words = set(stopwords.words(stop_lang))

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = _preprocess_line(line, stop_words)
            if s:
                keep.append(s)

    Path(cleaned_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cleaned_path, "w", encoding="utf-8") as out:
        out.write("\n".join(keep))

    print(f"Cleaned file saved in {cleaned_path} ({len(keep)} sentences)")


# ============================================
# CONVERSION TO CONLLU

def lines_to_conllu(lang, input_path, output_path, start_id=1):
    """Convert cleaned text into CoNLL-U format using Stanza."""
    start_time = time.time()
    nlp = stanza.Pipeline(
        lang=lang,
        processors="tokenize,pos,lemma",
        use_gpu=True,
        tokenize_no_ssplit=True,
        pos_batch_size=500
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sent_id = start_id
    n_done = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:

        for raw_line in fin:
            line = raw_line.strip()
            if not line:
                continue

            doc = nlp(line)
            if not doc.sentences:
                continue

            sent = doc.sentences[0]
            fout.write(f"# sent_id = {sent_id}\n")
            fout.write(f"# text = {line}\n")

            for i, w in enumerate(sent.words, start=1):
                form   = w.text or "_"
                lemma  = w.lemma or form
                upos   = w.upos or "_"
                xpos   = w.xpos or "_"
                feats  = w.feats if w.feats is not None else "_"
                head   = w.head if w.head is not None else 0
                deprel = w.deprel or "_"
                fout.write(f"{i}\t{form}\t{lemma}\t{upos}\t{xpos}\t{feats}\t{head}\t{deprel}\t_\t_\n")

            fout.write("\n")
            sent_id += 1
            n_done += 1

            if n_done % 1000 == 0:
                print(f"... {n_done} sentences processed")

    dt = time.time() - start_time
    print(f"CoNLL-U written to {out_path} — {n_done} sentences, {dt:.1f}s")


#============================================
# MAIN EXECUTION

if __name__ == "__main__":
    datasets = [
        {"year": "2023", "input": r"..\data\spa_news_2023_100K-sentences.txt"},
        #{"year": "2024", "input": r"..\data\spa_news_2024_100K-sentences.txt"}
    ]

    lang = "es"  # change to "es" if Spanish models are used

    for data in datasets:
        year = data["year"]
        input_path = data["input"]
        cleaned_path = fr"..\data\pre_clean_spa_{year}_100k.txt"
        conllu_path = fr"..\data\sentences_spa_{year}_100k.conllu"

        print(f"\n=== Processing {year} dataset ===")
        clean_lines(input_path, cleaned_path, lang)
        lines_to_conllu(lang, cleaned_path, conllu_path)
        print(f"Finished processing {year} dataset.\n")

    print("All datasets processed successfully.")
