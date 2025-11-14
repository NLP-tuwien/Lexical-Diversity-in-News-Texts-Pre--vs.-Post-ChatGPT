import stanza
from pathlib import Path
import re
import nltk
from nltk.corpus import stopwords
import time

# -----------------------------------------------------------
# PREPROCESADO PARA ML (tu versión original)
# -----------------------------------------------------------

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


# -----------------------------------------------------------
# PREPROCES RULE-BASED METHODS

def _preprocess_line_base_rules(line):
    """
    Limpieza mínima para RULE-BASED METHODS:
    - lowercase
    - espacios múltiples
    - quitar caracteres rotos/encoding
    - NO stopwords
    - NO borrar puntuación
    - NO borrar números
    - NO lematizar
    """
    s = line.strip()
    if not s:
        return None

    s = s.lower()

    s = s.encode("utf-8", "ignore").decode("utf-8", "ignore")

    s = re.sub(r"\s+", " ", s).strip()

    #avoid very short sentences
    if len(s) < 3:
        return None

    return s

def clean_lines_base_rules(input_path, output_path):
    keep = []
    count = 0

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = _preprocess_line_base_rules(line)
            if s:
                keep.append(s)

            count += 1
            if count % 1000 == 0:
                print(f"... {count} lines processed")

    with open(output_path, "w", encoding="utf-8") as out:
        out.write("\n".join(keep))

    print(f"Base-rules cleaned file saved in {output_path}")
    print(f"Total lines processed: {count}")



# -----------------------------------------------------------
# CONLLU 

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
                fout.write(f"{i}\t{form}\t{lemma}\t{upos}\t{xpos}\t{feats}\t{head}\t{deprel}\t_\t_\n")

            fout.write("\n")
            sent_id += 1
            n_done += 1
            if n_done % 1000 == 0:
                print(f"... {n_done} sentences processed")

    dt = time.time() - t0
    print(f"CoNLL-U written to {out_path} — {n_done} sentences, {dt:.1f}s")


#-----------------------------------------------------------
#applying the base rule preprocessing and conllu conversion together

if __name__ == "__main__":

    #raw_2023 = "data/spa_news_2023_100k-sentences.txt"
   # raw_2024 = "data/spa_news_2024_100k-sentences.txt"
    raw_2020 = "data/spa_news_2020_100k-sentences.txt"
    raw_2019 = "data/spa_news_2019_100k-sentences.txt"

    out_2020 = "data/spa_2020_baserule.txt"
    out_2019 = "data/spa_2019_baserule.txt"

    print("=== Base-Rule Preprocessing Started ===")

    # Process 2020 dataset
    print("Processing Spanish 2020...")
    clean_lines_base_rules(raw_2020, out_2020)

    # Process 2024 dataset
    print("Processing Spanish 2019...")
    clean_lines_base_rules(raw_2019, out_2019)

    print("=== Base-Rule Preprocessing Completed ===")
