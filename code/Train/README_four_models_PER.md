# Huấn luyện lại bốn mô hình với PER

Mỗi mô hình học mới 800 episode, ReLU, seed 42: DQN, DQN + Safety,
DQN + Safety + BFS, Proposed Hybrid DQN. Mỗi mô hình có replay PER riêng,
alpha=.6, beta=.4 → 1 theo 200000 quyết định môi trường, priority eps=1e-6.
Mạng 204–256–128–25, DQN thường; kiến trúc từng khối điều khiển giữ nguyên.

Cùng lịch epsilon=1 trong 100 episode đầu, rồi nhân .995, sàn .05. Đây là
lịch chung của lượt mới. Bộ uniform bốn mô hình cũ không giữ epsilon 100
episode; vì vậy không quy tất cả khác biệt cũ/mới cho riêng PER.

Môi trường đã dùng: Python 3.12.14, torch 2.14.1+cpu, numpy 2.3.5,
matplotlib 3.11.2. Virtualenv không nằm trong bộ ZIP.

Chạy từ thư mục dự án, với output-dir mới:

```powershell
& '.\.venv-dqn\Scripts\python.exe' -m unittest test_relu_ablation test_per_integration -v
& '.\.venv-dqn\Scripts\python.exe' '.\dqn_per\test_per.py' -v
& '.\.venv-dqn\Scripts\python.exe' '.\run_relu_ablation.py' --models dqn safety safety_bfs hybrid --epsilon-hold 100 --replay per --output-dir '.\runs\four_models_per_hold100_800_seed42'
& '.\.venv-dqn\Scripts\python.exe' '.\verify_relu_ablation.py' '.\runs\four_models_per_hold100_800_seed42'
& '.\.venv-dqn\Scripts\python.exe' '.\summarize_four_models_per.py' '.\runs\four_models_per_hold100_800_seed42'
& '.\.venv-dqn\Scripts\python.exe' '.\plot_relu_ablation_results.py' '.\runs\four_models_per_hold100_800_seed42'
& '.\.venv-dqn\Scripts\python.exe' '.\package_four_models_per.py' '.\runs\four_models_per_hold100_800_seed42'
```

Thêm `--smoke-test` chỉ chạy thử 2 episode/model; không thay cho lượt đầy đủ.
Checkpoint phục vụ inference, chưa lưu replay/RNG để khôi phục chính xác training.
Target lấy max trên cả 25 hành động và giữ cách kết thúc episode của môi trường cũ.
PER chỉ dùng khi huấn luyện. Table_5.csv đo thời gian chọn hành động và khối
điều khiển khi inference, không đo chi phí lấy mẫu/cập nhật priority của PER.

Các file `runs/dqn_stable_800_seed42/config.json` và `final_model.pth` trong
gói đầy đủ là nguồn cấu hình/lưu vết lịch sử mà runner kiểm tra. Khi
`--models dqn safety safety_bfs hybrid`, cả log, kết quả test lẫn hình DQN
đều lấy từ thư mục `dqn/` của lượt PER mới.

Kết quả và cấu hình nằm trong `README_four_models_PER_results.md` của run.
Ảnh được đóng thành ZIP riêng, CSV thành ZIP riêng và code/checkpoint có
trong ZIP đầy đủ. Mọi file kết quả cũ được giữ nguyên.
