import time
import torch
from src.model_utils import LayerDistributor

def benchmark_split(layer_map, prompt="수학 문제 하나 풀어줘."):
    distributor = LayerDistributor("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    model = distributor.load_model_partitioned(layer_map)
    tokenizer = distributor.tokenizer
    
    inputs = tokenizer(prompt, return_tensors="pt").to(0)
    
    # 워밍업
    _ = model.generate(**inputs, max_new_tokens=5)
    
    # 실제 속도 측정
    start_time = time.time()
    outputs = model.generate(**inputs, max_new_tokens=50)
    end_time = time.time()
    
    print(f"\n배치 {layer_map} 처리 시간: {end_time - start_time:.4f}초")
    return end_time - start_time

if __name__ == "__main__":
    # 실험 1: 균등 분할
    map_equal = {0: [0, 7], 1: [8, 15], 2: [16, 23], 3: [24, 31]}
    benchmark_split(map_equal)
    
    # 실험 2: 불균형 분할 (Seesaw의 Re-sharding 상황 가정)
    # 0번 GPU에 부하가 많다고 가정하고 레이어를 뒤로 밀어봄
    map_unequal = {0: [0, 3], 1: [4, 15], 2: [16, 23], 3: [24, 31]}
    benchmark_split(map_unequal)