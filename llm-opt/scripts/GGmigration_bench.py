import torch
import time

def test_weight_migration():
    # 1. 테스트용 레이어 가중치 생성 (Llama-8B의 한 레이어 크기 약 250MB~400MB 가정)
    # 실제 레이어 하나를 bfloat16으로 로드하면 이 정도 크기가 됩니다.
    tensor_size = (4096, 4096) 
    weight = torch.randn(tensor_size, dtype=torch.bfloat16).cuda(0)
    
    print(f"이동할 가중치 크기: {weight.element_size() * weight.nelement() / 1024**2:.2f} MB")

    # 2. GPU 0 -> GPU 1 이동 속도 측정
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    
    start_time = time.time()
    
    # Seesaw식 리샤딩 시뮬레이션: .to()를 사용한 직접 이동
    migrated_weight = weight.to("cuda:1")
    
    torch.cuda.synchronize(1)
    end_time = time.time()
    
    duration = end_time - start_time
    bandwidth = (weight.element_size() * weight.nelement() / 1024**3) / duration # GB/s
    
    print(f"이동 시간: {duration:.4f}초")
    print(f"측정된 대역폭: {bandwidth:.2f} GB/s")

if __name__ == "__main__":
    test_weight_migration()