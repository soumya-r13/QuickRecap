import time
import warnings
import mlx.core as mx
import mlx_whisper
from mlx_lm import load, generate

warnings.filterwarnings("ignore", message="mx.metal.device_info is deprecated")

class QuickRecap:
    def __init__(self, llm_model_id="mlx-community/Llama-3.2-3B-Instruct-4bit"):
        print(f"\nInitializing QuickRecap on Apple Silicon...")
        
        # 1. Load the LLM
        # used a 4-bit quantized model to fit in memory :')
        print(f"Loading the LLM: {llm_model_id}")
        self.llm_model, self.llm_tokenizer = load(llm_model_id)
        print("LLM loaded into Unified Memory.")

    def transcribe(self, audio_path):
        """
        Transcribes audio using MLX-optimized Whisper.
        """
        print(f"\nTranscribing {audio_path} (please wait a moment)")
        start_time = time.time()
        
        # The 'tiny' model is speedy but 'base' or 'small' gives better accuracy :)
        result = mlx_whisper.transcribe(audio_path, path_or_hf_repo="mlx-community/whisper-base-mlx")
        
        text = result["text"]
        duration = time.time() - start_time
        print(f"Transcription complete ({duration:.2f}s)")
        return text

    def summarize(self, text):
        word_count = len(text.split())
        print(f"\nAnalyzing Context ({word_count} words)")

        if word_count < 1000:  # Short (< ~7 mins)
            mode = "concise"
            print(">> Mode: Concise")
            system_instruction = "You are a precise assistant. Extract only the distinct key points from the text. Return them as a clean list of bullet points. Do not write an intro or outro."
            token_limit = 250
            
        elif word_count < 4000:  # Normal (~7 to 30 mins)
            mode = "detailed"
            print(">> Mode: Detailed")
            system_instruction = "You are a professional analyst. Write a brief Executive Summary (2-3 sentences) capturing the main idea, followed by a list of Key Takeaways."
            token_limit = 500
            
        else:  # Long (> 30 mins) [hmm interesting...]
            mode = "comprehensive"
            print(">> Mode: Comprehensive")
            system_instruction = """
            You are an expert project manager. Analyze this long transcript and generate a structured report:
            1. Executive Summary (High-level overview)
            2. Key Discussion Points (The main topics debated)
            3. Action Items (Who needs to do what?)
            """
            token_limit = 800

        prompt = f"""
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        {system_instruction}
        <|eot_id|><|start_header_id|>user<|end_header_id|>
        {text}
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        """
        
        start_time = time.time()
        
        response = generate(
            self.llm_model, 
            self.llm_tokenizer, 
            prompt=prompt, 
            verbose=False, 
            max_tokens=token_limit
        )
        
        duration = time.time() - start_time
        print(f"Smart Summary generated in {duration:.2f}s")
        return response

if __name__ == "__main__":
    scribe = QuickRecap()
    audio_file = "sample_meeting.m4a" 
    
    try:
        # Step 1: Transcribe
        transcript = scribe.transcribe(audio_file)
        print(f"\n Transcript :\n{transcript.strip()}\n")
        
        # Step 2: Summarize
        summary = scribe.summarize(transcript)
        
       
        print("MEETING SUMMARY :")
       
        print(summary)
     
        
    except ValueError as e:
        print(f"Error! : {e}")
    except Exception as e:
        print(f"Error!: {e}. (Looks like you forget to put the '{audio_file}' in the folder :)?)")