import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from accelerate import init_empty_weights, load_checkpoint_and_dispatch

class LayerDistributor:
    def __init__(self, model_id):
        self.model_id = model_id
        self.config = AutoConfig.from_pretrained(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        
    def load_model_partitioned(self, layer_map):
        """
        layer_map: {0: [0, 7], 1: [8, 15], 2: [16, 23], 3: [24, 31]} 형태
        해당 GPU에 특정 범위의 레이어를 할당합니다.
        """
        print(f"--- 레이어 수동 분배 시작 ---")
        
        # 실제 Seesaw 구현을 위해 각 레이어를 직접 제어할 수 있도록 모델 로드
        # 여기서는 우선 HF의 device_map을 커스텀하게 생성하여 적용합니다.
        
        custom_map = {}
        # 1. Embedding 레이어 (보통 0번 GPU)
        custom_map["model.embed_tokens"] = 0
        
        # 2. Decoder Layers 분배
        for gpu_id, layer_range in layer_map.items():
            start, end = layer_range
            for i in range(start, end + 1):
                custom_map[f"model.layers.{i}"] = gpu_id
                
        # 3. 마지막 Norm 및 Head
        custom_map["model.norm"] = max(layer_map.keys())
        custom_map["lm_head"] = max(layer_map.keys())
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map=custom_map,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        
        for gpu_id in layer_map.keys():
            mem = torch.cuda.memory_allocated(gpu_id) / 1024**3
            print(f"GPU {gpu_id} 메모리 점유: {mem:.2f} GB")
            
        return model