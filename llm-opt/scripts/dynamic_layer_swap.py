import torch
import torch.nn as nn
import time

# 1. 테스트를 위한 아주 간단한 레이어 정의
class SimpleLayer(nn.Module):
    def __init__(self, dim=4096):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False).bfloat16()
        
    def forward(self, x):
        return self.linear(x)

def test_dynamic_layer_swap():
    dim = 4096
    # 두 개의 레이어를 각각 다른 GPU에 배치
    print("모델 초기화 중...")
    layer0 = SimpleLayer(dim).to("cuda:0")
    layer1 = SimpleLayer(dim).to("cuda:1")
    
    # 더미 입력값 (Batch=1, Seq=1, Dim=4096)
    input_tensor = torch.randn(1, 1, dim, dtype=torch.bfloat16).to("cuda:0")

    # --- STEP 1: 정상 추론 ---
    print("\n[Step 1] 기본 배치 추론 시작 (Layer0: GPU0, Layer1: GPU1)")
    with torch.no_grad():
        out0 = layer0(input_tensor)
        out1 = layer1(out0.to("cuda:1")) # 결과값을 GPU1로 넘겨서 계산
    print(f"Step 1 결과값 샘플: {out1.flatten()[:3]}")

    # --- STEP 2: 실시간 레이어 이동 (Seesaw 리샤딩 시뮬레이션) ---
    print("\n[Step 2] 레이어 이동 시작: Layer1 (GPU1 -> GPU0)")
    start_migration = time.time()
    
    # 가중치를 GPU0으로 옮김 (이게 우리가 11.49 GB/s로 성공한 그 동작!)
    layer1.to("cuda:0") 
    
    torch.cuda.synchronize(0)
    print(f"이동 완료! 소요 시간: {time.time() - start_migration:.4f}초")

    # --- STEP 3: 이동 후 추론 (이제 모든 계산이 GPU0에서 발생) ---
    print("\n[Step 3] 이동 후 추론 시작 (모든 레이어가 GPU0에 있음)")
    with torch.no_grad():
        out0_new = layer0(input_tensor)
        # 이제 .to("cuda:1")을 할 필요 없이 바로 GPU0에서 계산!
        out1_new = layer1(out0_new) 
    
    print(f"Step 2 결과값 샘플: {out1_new.flatten()[:3]}")

    # --- STEP 4: 무결성 검증 ---
    # 위치는 바뀌었지만 값은 소수점 단위까지 일치해야 합니다.
    diff = torch.abs(out1.to("cpu") - out1_new.to("cpu")).max()
    print(f"\n[검증] 원래 결과와 이동 후 결과의 최대 차이: {diff}")
    
    if diff < 1e-5:
        print("✅ 성공: 모델이 깨지지 않고 완벽하게 전송되었습니다!")
    else:
        print("❌ 실패: 값에 변형이 생겼습니다.")

if __name__ == "__main__":
    test_dynamic_layer_swap()