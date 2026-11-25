import torch
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
llm = None


def get_llm():
    """Initialize Qwen2.5-3B-Instruct only when answer generation is requested."""
    global llm
    if llm is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Select a Colab T4 GPU (Runtime -> Change runtime type) before loading the answer model."
            )

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map="auto",
        )

        generation_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=850,
            do_sample=False,
            return_full_text=False,
        )

        llm = ChatHuggingFace(llm=HuggingFacePipeline(pipeline=generation_pipeline))
    return llm


print("Qwen model is initialized only when answer generation is run.")