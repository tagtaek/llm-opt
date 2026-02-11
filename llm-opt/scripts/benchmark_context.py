import torch
import time

def benchmark_migration(seq_len):
    dim = 4096
    # 가중치 32MB + KV Cache (Batch 1, Seq L, Dim 4096, K/V 2개)
    # KV Cache 크기: seq_len * dim * 2(K,V) * 2(bfloat16) bytes
    kv_cache = torch.randn(1, seq_len, dim, 2, dtype=torch.bfloat16).to("cuda:1")
    
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    
    start = time.time()
    # KV Cache 이사
    migrated_kv = kv_cache.to("cuda:0")
    torch.cuda.synchronize(0)
    
    duration = time.time() - start
    size_mb = (kv_cache.nelement() * kv_cache.element_size()) / 1024**2
    print(f"SeqLen {seq_len:5d} | Size: {size_mb:7.2f} MB | Time: {duration:7.4f}s")

if __name__ == "__main__":
    print("--- 문맥 길이에 따른 리샤딩 비용 측정 ---")
    for s in [128, 512, 1024, 2048, 4096]:
        benchmark_migration(s)


# python scripts/benchmark_context.py
# --- 문맥 길이에 따른 리샤딩 비용 측정 ---
# SeqLen   128 | Size:    2.00 MB | Time:  0.5383s
# SeqLen   512 | Size:    8.00 MB | Time:  0.0010s
# SeqLen  1024 | Size:   16.00 MB | Time:  0.0020s
# SeqLen  2048 | Size:   32.00 MB | Time:  0.0039s
# SeqLen  4096 | Size:   64.00 MB | Time:  0.0076s