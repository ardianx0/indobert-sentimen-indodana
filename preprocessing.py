import re

SLANG = {
    "gak":"tidak","ga":"tidak","gk":"tidak","gx":"tidak","nggak":"tidak","ngga":"tidak","nggk":"tidak",
    "enggak":"tidak","engga":"tidak","kagak":"tidak","gag":"tidak","tdk":"tidak","ndak":"tidak",
    "yg":"yang","dgn":"dengan","utk":"untuk","untk":"untuk","krn":"karena","karna":"karena",
    "bgt":"banget","bngt":"banget","sdh":"sudah","udh":"sudah","udah":"sudah",
    "blm":"belum","blum":"belum","jg":"juga","aja":"saja","aj":"saja","tp":"tapi","tpi":"tapi",
    "klo":"kalau","kalo":"kalau","klw":"kalau","bsa":"bisa","sy":"saya",
    "apk":"aplikasi","app":"aplikasi","bgus":"bagus","bagud":"bagus","mantaf":"mantap","mantab":"mantap",
    "sngt":"sangat","sgt":"sangat","trs":"terus","trus":"terus","pdhl":"padahal","jgn":"jangan",
}

EMOJI = {"👍":" bagus ","😍":" senang ","🥰":" senang ","😊":" senang ","👎":" jelek ",
         "😡":" marah ","🤬":" marah ","😠":" marah ","😭":" sedih ","😢":" sedih "}

def clean_text(text):
    """Data cleaning: huruf kecil, hapus URL, mention, simbol aneh, huruf berulang."""
    text = str(text).lower()
    for e, w in EMOJI.items():
        text = text.replace(e, w)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?]", " ", text)
    text = re.sub(r"([a-z.,!?])\1{2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()

def preprocess(text):
    """Data processing: normalisasi slang. Stopword TIDAK dibuang karena IndoBERT butuh konteks kalimat."""
    def ganti(m):
        return SLANG.get(m.group(0), m.group(0))
    return re.sub(r"[a-z]+", ganti, clean_text(text))
