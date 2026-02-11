import torch
import torch.nn as nn
import time

class SeesawLayer(nn.Module):
    def __init__(self, dim=4096):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False).bfloat16()
        
    def forward(self, x, past_kv=None):
        # 실제로는 여기서 Attention 연산을 하지만, 테스트를 위해 단순화합니다.
        current_out = self.linear(x)
        
        # 새로운 KV 생성 (기존 KV에 현재 입력의 특징을 누적한다고 가정)
        new_kv = x.clone().detach() 
        if past_kv is not None:
            new_kv = torch.cat([past_kv, new_kv], dim=1) # 문맥이 길어짐
            
        return current_out, new_kv

def test_kv_cache_migration():
    dim = 4096
    seq_len = 10 # 이미 10단어를 읽은 상태라고 가정
    
    print("1. 초기화: 레이어와 이전 KV Cache를 GPU 1에 생성")
    layer = SeesawLayer(dim).to("cuda:1")
    # 10개 토큰에 대한 KV Cache (Batch, Seq, Dim)
    old_kv_cache = torch.randn(1, seq_len, dim, dtype=torch.bfloat16).to("cuda:1")
    
    # 다음 단어 입력 (11번째 단어)
    next_input = torch.randn(1, 1, dim, dtype=torch.bfloat16).to("cuda:1")

    # --- STEP 1: GPU 1에서 11번째 단어 추론 ---
    with torch.no_grad():
        out_gpu1, updated_kv_gpu1 = layer(next_input, old_kv_cache)
    print(f"Step 1 (GPU1) 결과값 샘플: {out_gpu1.flatten()[:3]}")
    print(f"Step 1 KV Cache 크기: {updated_kv_gpu1.shape}")

    # --- STEP 2: Seesaw 리샤딩 (가중치 + KV Cache 통째로 이사) ---
    print("\n2. 리샤딩 시작: 가중치와 KV Cache를 GPU 1 -> GPU 0으로 이동")
    start_time = time.time()
    
    # 가중치 이동
    layer.to("cuda:0")
    # KV Cache 이동 (실제 Seesaw는 여기서 CPU를 거치거나 P2P를 씀)
    migrated_kv_cache = updated_kv_gpu1.to("cuda:0")
    # 입력값도 이동
    next_input_gpu0 = next_input.to("cuda:0")
    
    torch.cuda.synchronize(0)
    print(f"이동 완료! 소요 시간: {time.time() - start_time:.4f}초")

    # --- STEP 3: GPU 0에서 12번째 단어 추론 (연속성 확인) ---
    print("\n3. 이동 후 GPU 0에서 다음 단어(12번째) 추론")
    with torch.no_grad():
        # GPU 1에서 만든 KV Cache를 그대로 이어서 사용!
        out_gpu0, final_kv_gpu0 = layer(next_input_gpu0, migrated_kv_cache)
    
    print(f"Step 3 (GPU0) 결과값 샘플: {out_gpu0.flatten()[:3]}")
    print(f"Step 3 최종 KV Cache 크기: {final_kv_gpu0.shape}")

    # --- 검증 ---
    if final_kv_gpu0.device.type == 'cuda' and final_kv_gpu0.device.index == 0:
        if final_kv_gpu0.shape[1] == seq_len + 2: # 10(초기) + 1(11번째) + 1(12번째)
            print("\n✅ 성공: 가중치와 기억(KV Cache)이 끊김 없이 이사 완료되었습니다!")
        else:
            print("\n❌ 실패: 문맥(Sequence Length) 유지에 문제가 있습니다.")

if __name__ == "__main__":
    test_kv_cache_migration()