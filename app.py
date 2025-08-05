import streamlit as st
import json
import os
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from huggingface_hub import login

# Custom CSS for attractive design
st.markdown("""
<style>
    .main-header {
        background: #1a1a1a;
        padding: 2rem;
        border-radius: 20px;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    .question-box {
        background: #2d2d2d;
        padding: 2rem;
        border-radius: 20px;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    .answer-box {
        background: #1e3a8a;
        padding: 2rem;
        border-radius: 20px;
        color: #ffffff;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    .sample-question {
        background: #374151;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .sample-question:hover {
        background: #4b5563;
        transform: translateY(-4px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2);
    }
    
    .stTextInput > div > div > input {
        border-radius: 12px;
        border: none;
        background: #374151;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    .stTextArea > div > div > textarea {
        border-radius: 12px;
        border: none;
        background: #374151;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    .stSelectbox > div > div > div {
        background: #374151;
        border: none;
        border-radius: 12px;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    .stButton > button {
        background: #3b82f6;
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.2);
    }
    
    .stButton > button:hover {
        background: #2563eb;
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(59, 130, 246, 0.3);
    }
    
    /* Dark theme for the entire app */
    .stApp {
        background: #111827;
    }
    
    .main .block-container {
        background: #111827;
    }
    
    .sidebar .sidebar-content {
        background: #1f2937;
    }
    
    /* Remove all sidebar boxes and containers */
    .sidebar .stMarkdown {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Remove all borders and boxes */
    .stMarkdown {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    
    /* Clean sidebar */
    .css-1d391kg {
        background: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

class QAModel:
    def __init__(self, model_name: str, hf_token: str):
        self.model_name = model_name
        self.hf_token = hf_token
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model()
    
    def load_model(self):
        try:
            # Login to Hugging Face Hub
            if self.hf_token:
                login(self.hf_token)
            
            with st.spinner(f"🚀 Loading model from {self.model_name}..."):
                # Load tokenizer and model directly from HF Hub
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    token=self.hf_token,
                    trust_remote_code=True
                )
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    token=self.hf_token,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                )
                
                self.model.to(self.device)
                self.model.eval()
                
            st.success(f"✅ Model loaded successfully from HF Hub!")
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            self.tokenizer = None
            self.model = None

    def generate_answer(self, question: str) -> str:
        if self.model is None or self.tokenizer is None:
            return "❌ Model not loaded. Please check the HF token and model path."
        
        try:
            # Prepare input for the model
            input_text = f"Question: {question}"
            
            # Tokenize input
            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate answer
            with st.spinner("🤔 Thinking..."):
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_length=256,
                        min_length=10,
                        do_sample=True,
                        temperature=0.7,
                        num_beams=4,
                        early_stopping=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
            
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            
            # Clean up the answer
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            
            # Debug info
            with st.sidebar:
                st.markdown("### 🔍 Debug Info")
                st.text(f"Input: {input_text}")
                st.text(f"Answer: {answer}")
                st.text(f"Model: {self.model_name}")
                st.text(f"Method: HF Hub Direct Access")
                st.text(f"Device: {self.device}")
                st.text(f"Input Tokens: {len(inputs['input_ids'][0])}")
                st.text(f"Output Tokens: {len(outputs[0])}")
            
            if len(answer) < 2 or answer.lower() in ['', 'none', 'unknown', 'n/a']:
                return "I'm sorry, I couldn't generate a proper answer."
            
            return answer
                
        except Exception as e:
            return f"❌ Error: {str(e)}"

def load_qa_dataset(file_path: str) -> List[Dict]:
    qa_pairs = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                qa_pairs.append(json.loads(line.strip()))
        return qa_pairs
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return []

def main():
    st.set_page_config(
        page_title="🤖 AI Q&A System",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Main header with gradient
    st.markdown("""
    <div class="main-header">
        <h1>🤖 AI Question & Answer System</h1>
        <p>Powered by Hugging Face Hub Direct Access</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar with attractive styling
    with st.sidebar:
        st.markdown("### 🔐 Authentication")
        hf_token = st.text_input(
            "Hugging Face Token:",
            value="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",
            type="password",
            help="Enter your HF token to access private models",
        )
        
        st.markdown("### ⚙️ Model Settings")
        model_name = st.selectbox(
            "Choose Model:",
            ["Yk8746/myfintunedmodel", "Yk8746/basemodel"],
            index=0,
            help="Select the model to use for answering questions"
        )

        # Model status
        if ('qa_model' not in st.session_state or 
            'model_name' not in st.session_state or 
            'hf_token' not in st.session_state or
            st.session_state.model_name != model_name or
            st.session_state.hf_token != hf_token):
            
            if hf_token:
                st.session_state.qa_model = QAModel(model_name, hf_token)
                st.session_state.model_name = model_name
                st.session_state.hf_token = hf_token
            else:
                st.warning("⚠️ Please enter your HF token first")

        qa_model = st.session_state.get('qa_model', None)
        
        # Model info
        st.markdown("### 📊 Model Info")
        st.write(f"**Model:** {model_name}")
        st.write(f"**Status:** {'✅ Loaded' if qa_model and qa_model.model is not None else '❌ Not Loaded'}")
        st.write(f"**Method:** HF Hub Direct Access")
        st.write(f"**Token:** {'✅ Configured' if hf_token else '❌ Missing'}")

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### 📝 Ask Your Question")
        question = st.text_area(
            "Enter your question here:",
            height=120,
            placeholder="e.g., What is machine learning?",
            key="question_input"
        )

        if st.button("🚀 Generate Answer", use_container_width=True, key="generate_btn"):
            if question.strip():
                if qa_model and qa_model.model is not None:
                    answer = qa_model.generate_answer(question)
                    
                    st.markdown("### 💡 Answer")
                    st.write(answer)
                else:
                    st.error("❌ Model not loaded. Please check your HF token and try again.")
            else:
                st.warning("⚠️ Please enter a question.")

    with col2:
        st.markdown("### 📋 Sample Questions")
        qa_pairs = load_qa_dataset("qa_dataset.jsonl")
        if qa_pairs:
            for i, qa in enumerate(qa_pairs[:5]):
                st.markdown(f"**Q{i+1}:** {qa['question']}")
                if st.button(f"🎯 Use Q{i+1}", key=f"use_q{i}", use_container_width=True):
                    st.session_state.question_input = qa['question']
                    st.rerun()
        else:
            st.info("📝 No sample questions available.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Built with ❤️ using Streamlit & Hugging Face Hub</p>
        <p>Direct access without local downloads!</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
