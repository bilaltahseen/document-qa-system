from transformers import AutoModelForCausalLM, AutoTokenizer
from pypdf import PdfReader
import io
import torch
from app.constants.config import MODEL_NAME, DEVICE

class QASystem:
    def __init__(self):
        self.device = torch.device(DEVICE)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        reader = PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    def answer_question(self, context: str, question: str) -> str:
        user_prompt = f"""Use the following context to answer questions:

{context}

{question}"""

        message = [
            {"role": "system", "content": "Always respond in English, regardless of the input language used by the user."},
            {"role": "user", "content": user_prompt}
        ]

        input_ids = self.tokenizer.apply_chat_template(
            message,
            add_generation_prompt=True,
            return_tensors="pt",
            tokenize=True,
        ).to(self.device)

        output = self.model.generate(
            input_ids,
            do_sample=False,
            max_new_tokens=512,
        )

        # Decode only the new tokens
        generated_ids = output[0][input_ids.shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

# Global instance to be reused
qa_system = QASystem()
