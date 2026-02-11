import torch
import time
import sys

def test_seesaw_style_load():
    # 1. CPU에서 데이터 준비
    print("1. CPU에서 난수 생성 중...", flush=True)
    tensor_size = (4096, 4096 * 3) # 약 384MB (레이어 한 개 급)
    cpu_weight = torch.randn(tensor_size, dtype=torch.bfloat16)
    
    print("2. Pin Memory 할당 중 (고속도로 뚫는 중)...", flush=True)
    cpu_weight = cpu_weight.pin_memory()
    
    size_mb = cpu_weight.element_size() * cpu_weight.nelement() / 1024**2
    print(f"로드할 가중치 크기: {size_mb:.2f} MB", flush=True)

    # 2. 전송 시작
    device = torch.device("cuda:1")
    torch.cuda.synchronize(device)
    
    print("3. GPU 전송 시작...", flush=True)
    start_time = time.time()
    
    # 확실한 측정을 위해 non_blocking=False 사용
    gpu_weight = cpu_weight.to(device, non_blocking=False)
    
    torch.cuda.synchronize(device)
    end_time = time.time()
    
    duration = end_time - start_time
    bandwidth = (size_mb / 1024) / duration # GB/s
    
    print("-" * 30)
    print(f"최종 결과 -> 전송 시간: {duration:.4f}초")
    print(f"최종 결과 -> H2D 대역폭: {bandwidth:.2f} GB/s")
    print("-" * 30)

if __name__ == "__main__":
    test_seesaw_style_load()