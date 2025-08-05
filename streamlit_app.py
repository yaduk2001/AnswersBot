import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import json
import os

# Page configuration
st.set_page_config(
    page_title="AI Question Answering System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .question-box {
        background-color: #e8f4fd;
        padding: 0.5rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        cursor: pointer;
    }
    .question-box:hover {
        background-color: #d1e7dd;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_qa_dataset():
    """Load sample questions from the dataset"""
    try:
        questions = []
        with open("qa_dataset_improved_short.jsonl", 'r', encoding='utf-8') as f:
            for line in f:
                qa = json.loads(line.strip())
                questions.append(qa['question'])
        return questions[:5]  # Return first 5 questions
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return [
            "What is science?",
            "What are the main branches of science?",
            "What is physics?",
            "What is chemistry?",
            "What is the scientific method?"
        ]

class QAModel:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model()
    
    def load_model(self):
        try:
            with st.spinner(f"Loading model from {self.model_path}..."):
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
                self.model.to(self.device)
                self.model.eval()
            st.success(f"✅ Model loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading model from {self.model_path}: {str(e)}")
            st.error("Please make sure the model directory exists and contains valid model files.")
            self.model = None
            self.tokenizer = None
    
    def generate_answer(self, question: str, context: str = "") -> str:
        if self.model is None or self.tokenizer is None:
            return "Model not loaded. Please check the model path."
        
        try:
            if context:
                input_text = f"Context: {context}\nQuestion: {question}\nAnswer:"
            else:
                input_text = f"Question: {question}\nAnswer:"
            
            inputs = self.tokenizer(
                input_text, 
                return_tensors="pt", 
                max_length=256, 
                truncation=True, 
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generation parameters optimized for short answers
            generation_params = {
                "max_length": 256,  # Shorter for concise answers
                "num_beams": 3,
                "early_stopping": True,
                "do_sample": False,
                "pad_token_id": self.tokenizer.pad_token_id
            }
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **generation_params)
            
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = answer.strip()
            
            # Clean up the answer
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            
            if len(answer) < 5 or answer.lower() in ['', 'none', 'unknown', 'error', 'n/a']:
                return "I'm sorry, I couldn't generate a proper answer for this question. Please try rephrasing your question."
            
            return answer
        except Exception as e:
            return f"Error generating answer: {str(e)}"

def main():
    # Main header
    st.markdown('<h1 class="main-header">🤖 AI Question Answering System</h1>', unsafe_allow_html=True)
    
    # Sidebar for model selection
    st.sidebar.title("⚙️ Settings")
    
    # Model selection
    model_options = {
        "Base Model": "base_model",
        "Fine-tuned Model": "finetuned_model"
    }
    
    selected_model = st.sidebar.selectbox(
        "Select Model:",
        list(model_options.keys()),
        index=1  # Default to fine-tuned model
    )
    
    model_path = model_options[selected_model]
    
    # Load model
    if 'qa_model' not in st.session_state or st.session_state.get('current_model') != model_path:
        st.session_state.qa_model = QAModel(model_path)
        st.session_state.current_model = model_path
    
    # Model info
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Current Model:** {selected_model}")
    st.sidebar.markdown(f"**Device:** {st.session_state.qa_model.device}")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📝 Ask a Question")
        
        # Question input
        question = st.text_input(
            "Enter your question:",
            placeholder="e.g., What is science?",
            key="question_input"
        )
        
        # Context input (optional)
        context = st.text_area(
            "Context (optional):",
            placeholder="Provide additional context if needed...",
            height=100,
            key="context_input"
        )
        
        # Generate button
        if st.button("🚀 Generate Answer", type="primary", use_container_width=True):
            if question.strip():
                with st.spinner("Generating answer..."):
                    answer = st.session_state.qa_model.generate_answer(question, context)
                
                st.markdown("### 💡 Answer:")
                st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
            else:
                st.warning("Please enter a question.")
    
    with col2:
        st.markdown("### 📋 Sample Questions")
        
        # Load sample questions
        sample_questions = load_qa_dataset()
        
        for i, sample_q in enumerate(sample_questions, 1):
            if st.button(f"Q{i}: {sample_q}", key=f"sample_{i}", use_container_width=True):
                st.session_state.question_input = sample_q
                st.rerun()
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        This AI system can answer questions about science topics based on the provided content.
        
        **Features:**
        - 🤖 Two model options (base and fine-tuned)
        - 📝 Short, concise answers
        - 🔄 Context-aware responses
        - ⚡ Fast generation
        """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Built with Streamlit • Powered by Transformers • Fine-tuned for Science Q&A"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main() 