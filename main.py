import streamlit as st
from langchain_helper import get_few_shot_db_chain
import re
import os

# 1. Page Configuration
st.set_page_config(page_title="T-Shirts Database", page_icon="👕", layout="centered")

# 2. Load External CSS
def local_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("style.css")

# 3. HTML Header (Clean UI)
st.markdown("""
    <div class="main-container">
        <h1 class="header-title">T-Shirts Database</h1>
        <p class="header-subtitle">Intelligent Natural Language Database Interface</p>
    </div>
""", unsafe_allow_html=True)

# 4. Input Section
question = st.text_input("", placeholder="e.g. What is the total stock of Nike XS shirts?", label_visibility="collapsed")

if question:
    with st.spinner("Analyzing Database..."):
        try:
            # 1. Get the Raw Chain Output from the database
            chain = get_few_shot_db_chain()
            raw_response = chain(question)
            sql_data = raw_response["result"] 

            # 2. Setup the Refiner Gemini
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5)

            # 3. Refined Prompt for Human Output
            refiner_prompt = f"""
            You are a business analyst of a T-shirt retail company (an Indian company).
            
            Original Question: {question}
            Technical Data: {sql_data}
            
            Task:
            - Convert the technical data into a single, clean, human sentence.
            - Format currency as Indian Rupees (e.g., ₹45,000).
            - STRICTLY AVOID using bold markers like asterisks (**) or double asterisks.
            - Just give the plain text result.
            """
            
            human_answer = llm.invoke(refiner_prompt).content

            # 4. Display in the Result Card
            st.markdown(f"""
                <div class="result-card">
                    <span class="label">Inventory Insight</span>
                    <div class="answer-text" style="font-size: 1.8rem; line-height: 1.4;">
                        {human_answer}
                    </div>
                </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error("I encountered an error while processing the values.")
# 7. Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.caption("Database Q&A system built with LangChain and Google Gemini API")