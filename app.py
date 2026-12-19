from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import *

wnl =WordNetLemmatizer()
tv=TfidfVectorizer()

def cleanner(text):
    text =text.lower()
    text=word_tokenize(text)
    text =[x for x in text if x not in punctuation]
    text =[x for x in text if x not in stopwords.words("english")]
    text=[wnl.lemmatize(x) for x in text]
    text =",".join(text)
    return text

def extractPDF(pdf):
    reader =PdfReader(pdf)
    text=""
    for page in reader.pages:
        text =text + page.extract_text()
    return text

app=Flask(__name__)
@app.route("/",methods=["GET","POST"])
def home():
    if request.method == "POST":
        resume_pdf= request.files.get("resume_pdf")
        jd_pdf=request.files.get("jd_pdf")
        
        resume_pdf=extractPDF(resume_pdf)
        jd_pdf=extractPDF(jd_pdf)
        
        clean_resume1=cleanner(resume_pdf)
        clean_jd=cleanner(jd_pdf)
        
        vector=tv.fit_transform([clean_resume1,clean_jd])
        vector1=vector[0]
        vector2=vector[1]
        
        cs=cosine_similarity(vector1,vector2)
        cs=cs[0][0]
        
        cs=round(cs*100,2)
        msg="score is"+str(cs)
        return render_template("home.html",msg=msg)
    else:
        return render_template("home.html")
    
if __name__=="__main__":
    app.run(debug=True,use_reloader=True)