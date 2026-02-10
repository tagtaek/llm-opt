# src/tracker.py
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib.pyplot as plt
import os

class EntropyTracker:
    def __init__(self, model_id, device="cuda:0"):
        print(f"모델 로딩 중: {model_id} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # 5070 Ti 4장을 효율적으로 쓰기 위해 device_map을 설정할 수 있게 열어둡니다.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.bfloat16, 
            device_map="auto" # 단일 GPU 테스트 시 "cuda:0", 분산 테스트 시 "auto"
        )
        self.entropy_history = []

    def calculate_entropy(self, logits):
        probs = F.softmax(logits, dim=-1)
        # 수치 안정성을 위해 log_softmax 사용
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        return entropy.item()

    def generate_with_entropy(self, prompt, max_new_tokens=500):
        self.entropy_history = []
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
        
        # KV Cache를 사용하기 위해 'past_key_values' 활용
        past_key_values = None
        generated_ids = input_ids
        
        print(f"--- 생성 시작 ---")
        for i in range(max_new_tokens):
            with torch.no_grad():
                # 마지막 토큰만 입력으로 넣고 과거 값(past_key_values)을 재사용
                outputs = self.model(
                    input_ids=generated_ids[:, -1:] if i > 0 else generated_ids,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                
                next_token_logits = outputs.logits[:, -1, :]
                past_key_values = outputs.past_key_values # 캐시 업데이트
                
                entropy = self.calculate_entropy(next_token_logits)
                self.entropy_history.append(entropy)
                
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
                generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
                
                token_str = self.tokenizer.decode(next_token_id[0])
                print(token_str, end="", flush=True)
                
                if next_token_id == self.tokenizer.eos_token_id:
                    break
        print("\n--- 생성 완료 ---")
        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=False)

    def save_plot(self, save_path="experiments/plots/entropy_plot.png"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(12, 5))
        plt.plot(self.entropy_history, label='Token Entropy', color='blue', alpha=0.7)
        plt.axhline(y=sum(self.entropy_history)/len(self.entropy_history), 
                    color='red', linestyle='--', label='Avg Entropy')
        plt.title('Entropy Fluctuations during Reasoning')
        plt.xlabel('Token Index')
        plt.ylabel('Entropy')
        plt.legend()
        plt.grid(True)
        plt.savefig(save_path)
        print(f"그래프가 저장되었습니다: {save_path}")
        plt.close()

# 테스트 코드 (직접 실행할 때만 동작)
if __name__ == "__main__":
    tracker = EntropyTracker("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", device="cuda:0")
    prompt = """<|begin_of_text|><|User|>다음 문제를 풀기 위해 천천히 생각하고 정답을 말해줘:
        어떤 수를 7로 나누면 3이 남고, 5로 나누면 2가 남는 가장 작은 양의 정수는?
        <|Assistant|>
        <|thought|>
        """
    tracker.generate_with_entropy(prompt)
    tracker.save_plot()

#  가상환경 활성화 확인 후
# export PYTHONPATH=$PYTHONPATH:$(pwd)
# python src/tracker.py

# EntropyTracker 클래스는 그대로 두고, __init__의 device_map 부분만 수정하여 모델을 여러 GPU에 걸치게 만들 수 있습니다.

# generate_with_entropy 로직은 그대로 유지하면서, outputs = self.model(generated_ids) 부분이 여러 GPU를 통과하며 연산되도록 src/model_utils.py에서 관리하게 됩니다.

# 즉, **분석 로직(Entropy)**과 **실행 인프라(GPU Partitioning)**를 분리해 놓았기 때문에 인프라 설정만 바꾸면 분석 코드는 그대로 쓸 수 있는 것이죠.