import streamlit as st
from transformers import pipeline
import pdfplumber
import pytesseract
from PIL import Image

summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

st.title("Document Summary Assistant")

uploaded_file=st.file_uploader("Upload pdf or image")

if uploaded_file is not None:
  if uploaded_file.type=="application/pdf":
    with pdfplumber.open(uploaded_file)as pdf:
      text="".join([page.extract_text() for page in pdf.pages if page.extract_text()])

  else:
    img=Image.open(uploaded_file)
    text=pytesseract.image_to_string(img)


  if text:
    summary =summarizer(text,max_length=100,min_length=30,do_sample=False)
    st.subheader("summary")
    st.write(summary[0]['summary_text'])
  else:
    st.warning("No text could be extracted from this file.")
