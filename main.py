from __future__ import unicode_literals
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from urllib.request import urlopen
import os
from transformers import T5Tokenizer, T5ForConditionalGeneration, T5Config
import torch
import pandas as pd
from flask import Flask, render_template, request, session, redirect, flash, url_for
import json
from flask_sqlalchemy import SQLAlchemy
# from werkzeug.security import generate_password_hash ,checked_password_hash
from nltk_summarization import nltk_summarizer
# from flask import Flask, render_template, url_for, request
from spacy_summarization import text_summarizer
from gensim.summarization import summarize
from summarizer import Summarizer

import requests
from bs4 import BeautifulSoup
import nltk
# nltk.download('stopwords')
model = T5ForConditionalGeneration.from_pretrained('t5-small')
tokenizer = T5Tokenizer.from_pretrained('t5-small')
device = torch.device('cpu')
# b=Summarizer()
# from transformers import *
# custom_config = AutoConfig.from_pretrained('allenai/scibert_scivocab_uncased')
# custom_config.output_hidden_states=True
# custom_tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased')
# custom_model = AutoModel.from_pretrained('allenai/scibert_scivocab_uncased', config=custom_config)

with open('config.json', 'r') as c:
    params = json.load(c)["params"]
local_server = True
app = Flask(__name__, template_folder='templates')
app.secret_key = 'super-secret-key'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False


# from urllib.request import urlopen

# Sumy Pkg

# Sumy

def sumy_summary(docx):
    parser = PlaintextParser.from_string(docx, Tokenizer("english"))
    lex_summarizer = LexRankSummarizer()
    summary = lex_summarizer(parser.document, 3)
    summary_list = [str(sentence) for sentence in summary]
    result = ' '.join(summary_list)
    return result

# def b(rawtext):
#     # model = Summarizer()
#     result = b(raw_text, min_length=20)
#     summary = "".join(result)
#     return summary


def t5(rawtext):
    preprocess_text = rawtext.strip().replace("\n", "")
    t5_prepared_Text = "summarize: "+preprocess_text
    tokenized_text = tokenizer.encode(
        t5_prepared_Text, return_tensors="pt").to(device)
    summary_ids = model.generate(tokenized_text,
                                 num_beams=4,
                                 no_repeat_ngram_size=2,
                                 min_length=30,
                                 max_length=100,
                                 early_stopping=True)
    output = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return output


# def sci(rawtext):
#     model = Summarizer(custom_model=custom_model,
#                        custom_tokenizer=custom_tokenizer)
#     result = model(rawtext)
#     return result


def get_wiki_content(url):
    req_obj = requests.get(url)
    text = req_obj.text
    soup = BeautifulSoup(text)
    all_paras = soup.find_all("p")
    wiki_text = ''
    for para in all_paras:
        wiki_text += para.text
    return wiki_text


def top10_sent(url):
    required_text = get_wiki_content(url)
    stopwords = nltk.corpus.stopwords.words("english")
    sentences = nltk.sent_tokenize(required_text)
    words = nltk.word_tokenize(required_text)
    word_freq = {}
    for word in words:
        if word not in stopwords:
            if word not in word_freq:
                word_freq[word] = 1
            else:
                word_freq[word] += 1

    max_word_freq = max(word_freq.values())
    for key in word_freq.keys():
        word_freq[key] /= max_word_freq

    sentences_score = []
    for sent in sentences:
        curr_words = nltk.word_tokenize(sent)
        curr_score = 0
        for word in curr_words:
            if word in word_freq:
                curr_score += word_freq[word]
        sentences_score.append(curr_score)

    sentences_data = pd.DataFrame(
        {"sent": sentences, "score": sentences_score})
    sorted_data = sentences_data.sort_values(
        by="score", ascending=False).reset_index()

    top10_rows = sorted_data.iloc[0:11, :]

    #top_10 = list(sentences_data.sort_values(by = "score",ascending = False).reset_index().iloc[0:11,"sentences"])
    return " ".join(list(top10_rows["sent"]))


if(local_server):
    app.config['SQLALCHEMY_DATABASE_URI'] = params['local_uri']
else:
    app.config['SQLALCHEMY_DATABASE_URI'] = params['prod_uri']

db = SQLAlchemy(app)


class Register(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50), nullable=False)
    uname = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(80), nullable=False)
    mobile = db.Column(db.String(50), nullable=False)
    password = db.Column(db.String(80), nullable=False)


class Contact(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    fname = db.Column(db.String(50), nullable=False)
    lname = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(80), nullable=False)
    mobile = db.Column(db.String(80), nullable=False)
    msg = db.Column(db.String(80), nullable=False)


@app.route("/")
def home():
    return render_template('index.html', params=params)


@app.route("/about")
def about():
    return render_template("about.html", params=params)


@app.route("/url", methods=['GET', 'POST'])
def url():
    if(request.method == 'POST'):
        url = request.form.get("url")
        url_content = top10_sent(url)
    return render_template("dashboard.html", params=params, url_content=url_content)


@app.route("/summarize", methods=['GET', 'POST'])
def summy():
    if(request.method == 'POST'):
        rawtext = request.form['rawtext']
        final_summary_sumy = sumy_summary(rawtext)
        final_summary_nltk = nltk_summarizer(rawtext)
        final_summary = text_summarizer(rawtext)
        final_summary_gensim = summarize(rawtext)
        final_summary_transformer = t5(rawtext)
        # final_summary_b = b(rawtext)
        # final_summary_scibert=sci(rawtext)
    return render_template('dashboard.html', params=params, final_summary_sumy=final_summary_sumy, final_summary_nltk=final_summary_nltk, final_summary_spacy=final_summary, final_summary_gensim=final_summary_gensim, final_summary_transformer=final_summary_transformer)


@app.route("/register", methods=['GET', 'POST'])
def register():
    if(request.method == 'POST'):
        name = request.form.get('name')
        uname = request.form.get('uname')
        email = request.form.get('email')
        mobile = request.form.get('mobile')
        password = request.form.get('password')

        user = Register.query.filter_by(email=email).first()
        if user:
            flash('Account already exist!Please login', 'success')
            return redirect(url_for('register'))
        if not(len(name)) > 3:
            flash('length of name is invalid', 'error')
            return redirect(url_for('register'))
        if (len(mobile)) < 10:
            flash('invalid mobile number', 'error')
            return redirect(url_for('register'))
        if (len(password)) < 8:
            flash('length of password should be greater than 7', 'error')
            return redirect(url_for('register'))
        else:
            flash('You have registtered succesfully', 'success')

        entry = Register(name=name, uname=uname, mobile=mobile,
                         email=email, password=password)
        db.session.add(entry)
        db.session.commit()
    return render_template('register.html', params=params)


@app.route("/contact", methods=['GET', 'POST'])
def contact():
    if(request.method == 'POST'):
        fname = request.form.get('fname')
        lname = request.form.get('lname')
        email = request.form.get('email')
        mobile = request.form.get('mobile')
        msg = request.form.get('msg')
        entry = Contact(fname=fname, lname=lname,
                        mobile=mobile, email=email, msg=msg)
        db.session.add(entry)
        db.session.commit()
        if entry is not None:
            flash('Your feedback has been submitted', 'success')
    return render_template('contact.html', params=params)


@app.route("/login", methods=['GET', 'POST'])
def login():
    if (request.method == "GET"):
        if('email' in session and session['email']):
            return render_template('dashboard.html', params=params)
        else:
            return render_template("login.html", params=params)

    if (request.method == "POST"):
        email = request.form["email"]
        password = request.form["password"]

        login = Register.query.filter_by(
            email=email, password=password).first()
        if login is not None:
            session['email'] = email
            return render_template('dashboard.html', params=params)
        else:
            flash("plz enter right password", 'error')
            return render_template('login.html', params=params)


@app.route("/download")
def download():
    return render_template('final.html', params=params)


@app.route('/output', methods=['POST'])
def output():
    if request.method == 'POST':
        rawtext = request.form['textarea']
        final_summary_nltk = nltk_summarizer(rawtext)
        textvalue = request.form.get("textarea", None)
        return render_template('Output_Content.html', res=final_summary_nltk)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", params=params)


@app.route("/logout", methods=['GET', 'POST'])
def logout():
    session.pop('email')
    return redirect(url_for('home'))


if __name__ == "__main__":
    app.run(debug=True)
