"""Latih dan evaluasi model lokal, lalu buat aplikasi HTML mandiri."""
import json
import csv
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
def read(name):
    return (ROOT / name).read_text(encoding="utf-8")

slang = dict(gak="tidak",ga="tidak",ngga="tidak",nggak="tidak",gk="tidak",g="tidak",
             enggak="tidak",teu="tidak",bgt="banget",bgtt="banget",bgus="bagus",
             mantappp="mantap",mantep="mantap",alus="bagus",hadé="bagus",hade="bagus",
             goreng="buruk",butut="jelek",kasep="terlambat",maenna="mainnya",maen="main",
             maennya="mainnya",bgs="bagus",kren="keren",pemaen="pemain",kacauu="kacau",
             apik="bagus",maung="persib",ok="oke",kalahnya="kalah",menangnya="menang",
             jd="jadi",yg="yang",defense="pertahanan",solidnya="solid",bngt="banget",
             mengecewakan="kecewa",kekecewaan="kecewa",membanggakan="bangga",kebanggaan="bangga")
emoji={"💙":"bangga","🔥":"keren","👏":"hebat","👍":"bagus","😡":"kesal","👎":"buruk","😭":"sedih","😍":"keren","😞":"kecewa"}
negations = ["tidak","bukan","kurang","belum"]
def prepare(s):
    s = unicodedata.normalize("NFKC", s.lower())
    for k,v in emoji.items():
        s = s.replace(k," "+v+" ")
    s=re.sub(r"https?://\S+|@\w+", " ",s)
    words = re.findall("[a-z0-9]+",re.sub(r"([a-z])\1{2,}",r"\1",s))
    tokens=[]
    for w in words:
        w=slang.get(w,w)
        if tokens and tokens[-1] in negations:
            tokens[-1]+="_"+w
        else:
            tokens.append(w)
    return " ".join(tokens)

def build():
    rows=list(csv.DictReader(read("komentar.csv").splitlines()))
    train,test=([r for r in rows if r['bagian']==part] for part in ('latih','uji'))
    X,y = [prepare(r['teks']) for r in train], [r['label'] for r in train]
    T,z = [prepare(r['teks']) for r in test], [r['label'] for r in test]
    assert not set(X).intersection(T), "Ada duplikat lintas bagian"
    assert len(set(X))==len(X)
    vec=TfidfVectorizer(token_pattern=r"(?u)\b\w+\b",ngram_range=(1,2),lowercase=False)
    clf=LogisticRegression(max_iter=1000,C=6,random_state=42)
    clf.fit(vec.fit_transform(X),y)
    xt=vec.transform(T)
    pred=[label if xt[i].nnz else "Belum dikenali" for i,label in enumerate(clf.predict(xt))]
    labels=[*clf.classes_.tolist(), "Belum dikenali"]
    benar=sum(a==b for a,b in zip(z,pred))
    kosong=pred.count("Belum dikenali")
    report = classification_report(z,pred,labels=list(clf.classes_),digits=4,zero_division=0)
    report += "\nMatriks kebingungan (baris aktual, kolom prediksi)\n" + str(labels)+"\n"
    report += str(confusion_matrix(z,pred,labels=labels))
    print(report)
    (ROOT/"evaluasi.txt").write_text(f"Simulasi dengan {len(train)} komentar latih dan {len(test)} komentar uji buatan.\nBenar {benar}, salah {len(test)-benar-kosong}, belum dikenali {kosong}.\nAkurasi keseluruhan {benar/len(test):.2%}. Baris tanpa fitur dihitung sebagai tidak benar.\n"+report+"\n",encoding='utf-8')
    with (ROOT/"prediksi.csv").open("w",encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['teks','aktual','prediksi'])
        for r,p in zip(test,pred):
            w.writerow([r['teks'],r['label'],p])
    # Ekspor parameter saja. Browser menghitung skor dengan bobot yang sama.
    model=dict(slang=slang,emoji=emoji,negations=negations,
          labels=clf.classes_.tolist(),bias=clf.intercept_.tolist(),
          weights={k:[float(vec.idf_[i]),*clf.coef_[:,i].tolist()] for k,i in vec.vocabulary_.items()})
    html=read("template.html").replace("/*MODEL*/",json.dumps(model,ensure_ascii=False).replace('<',r'\u003c'))
    (ROOT/"PersibAI.html").write_text(html,encoding="utf-8")
    return vec,clf

if __name__=="__main__":
    build()
