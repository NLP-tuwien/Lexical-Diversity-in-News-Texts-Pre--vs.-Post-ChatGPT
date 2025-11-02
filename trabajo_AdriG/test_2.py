import stanza
from pathlib import Path
import re
import nltk
from nltk.corpus import stopwords
import time

# stanza.download("en")
# stanza.download("es")

def _preprocess_line(line, stop_words):
    s = line.strip()
    if not s:
        return None
    s = re.sub(r"^\d+\s+", "", s) # IDs
    s = re.sub(r"http\S+|www\S+", "", s) # URLs
    s = re.sub(r"\S+@\S+", "", s) # emails
    s = s.lower() # convert to lowercase
    s = re.sub(r"[^a-záéíóúüñ\s]", "", s) # remove non-alphabetic characters
    s = re.sub(r"\s+", " ", s).strip() # normalize spaces
    s = " ".join(w for w in s.split() if w not in stop_words) # remove stopwords
    if len(s.split()) < 4: # minimum sentence length
        return None
    return s

def clean_lines(input_path, cleaned_path, lang):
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

    with open(cleaned_path, "w", encoding="utf-8") as out:
        out.write("\n".join(keep))
    print(f"Cleaned file saved in {cleaned_path}")

def lines_to_conllu(lang, input_path, output_path, start_id=1):
    t0 = time.time()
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
                # cols: ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC
                fout.write(f"{i}\t{form}\t{lemma}\t{upos}\t{xpos}\t{feats}\t{head}\t{deprel}\t_\t_\n")

            fout.write("\n")
            sent_id += 1
            n_done += 1
            if n_done % 1000 == 0:
                print(f"... {n_done} sentences processed")

    dt = time.time() - t0
    print(f"CoNLL-U written to {out_path} — {n_done} sentences, {dt:.1f}s")

clean_lines("data/eng_news_2023_10K-sentences.txt", "data/pre_clean.txt", "en")
lines_to_conllu("en", "data/pre_clean.txt", "data/sentences.conllu")
