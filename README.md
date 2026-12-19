# safecert-lab — An toàn mà không chứng nhận được: chi phí hiệu chuẩn chính sách dừng

Mô phỏng quy mô đồ chơi của bài báo **Wu & Rus, "Safe but Not
Certified: The Calibration Cost of a Risk-Controlled Stopping Policy"**
(arXiv:2612.26192, nộp 16/12/2026).

Một *chính sách dừng* (cascade mô hình, phân loại có quyền từ chối,
agent lâm sàng) trả lời với độ bao phủ C và sai với rủi ro chọn lọc R;
an toàn khi R ≤ α và C ≥ γ. Kiểm định chứng nhận trên n ca hiệu chuẩn
mới chỉ được chứng nhận chính sách không an toàn với xác suất ≤ δ —
nhưng chính sách an toàn thật vẫn có thể trượt. Bài báo đo *thông tin
mỗi ca* I_R = C·kl(R‖α), I_C = kl(C‖γ), I_min = min(I_R, I_C): thời
gian chứng nhận trung bình tối ưu ~ log(1/δ)/I_min, và dùng nó để trả
lời bốn quyết định: cần bao nhiêu ca, chọn chính sách nào (biên an
toàn bao nhiêu), kiểm định nào dùng dữ liệu hiệu quả (exact so
Hoeffding–Bentkus), và ghi lại gì (kết quả luật đã chọn, ID luật, hay
episode đầy đủ phát lại mọi luật). Replay lâm sàng 367 ca của tác giả:
chính sách an toàn rẻ nhất chỉ được chứng nhận với xác suất 0,10,
một luật xác định khác 0,85, chính sách ngẫu nhiên 0,86 (số liệu tác
giả công bố; lab này tái lập các mốc tính được từ công thức, không có
dữ liệu lâm sàng).

## Cài đặt những gì

- **Thông tin & biên**: kl nhị phân, I_R/I_C/I_min, L/I_min, xấp xỉ
  bậc hai của biên (Corollary 4.1), biên cần thiết cho ngân sách n,
  cận dưới n·I_min ≥ kl(1−β‖δ) (Theorem 3.1(c)).
- **Kiểm định một lần chính xác**: ngưỡng (m_min, e_max[M]) từ đuôi
  nhị thức, lực tính chính xác qua phân phối (M, E) — không Monte
  Carlo; **Hoeffding–Bentkus** trên loss ℓ = W − αD + α và
  **Hoeffding** thuần, cùng tính lực chính xác.
- **Betting anytime**: hai quá trình wealth, cược Kelly oracle
  (tốc độ tăng trưởng đúng I_R/I_C) và mixture-of-bets trên lưới;
  mô phỏng thời gian chứng nhận; kiểm tra tính không hợp lệ của việc
  nhìn p-value sau mỗi ca.
- **Thông tin theo bản ghi**: outcome / ID / episode với luật biên
  nhất quán cấu trúc Σ (tối ưu KL trên simplex profile bằng
  Nelder–Mead tự cài), cận Neyman–Pearson một lần bằng liệt kê vector
  đếm + ngẫu nhiên hóa ngưỡng, tỉ lệ phương sai s do rút luật
  (Proposition 6.3), ví dụ hai luật mục 6 nguyên văn.
- **Chọn chính sách**: quy tắc thông tin κL/n, quy tắc biên cố định,
  quy tắc rẻ-nhất-an-toàn-theo-ước-lượng trên dữ liệu phát triển S ca;
  quy tắc bắt đầu hiệu chuẩn Remark 4.2.

## Phát hiện chính (benchmark 15 bảng, ~59 giây)

- **Tái lập DET gần tuyệt đối.** Với R = 0,183, C = 0,799 (số làm
  tròn bài báo): I_R = 0,01024 (bài báo 0,0101), L/I = 293 (297),
  lực tại 367 ca exact 0,856 / HB 0,618 (0,85 / 0,61), n90 =
  425 / 645 / 973 cho exact/HB/Hoeffding (431 / 658 / 986). Ước lượng
  bậc nhất L/kl(ℓ̄‖α) = 372 và L/(2C²(α−R)²) = 523 so mốc bài báo
  377 / 530.
- **Bẫy chính sách an toàn rẻ nhất là thật và dốc.** C = 0,85, n = 367:
  biên rủi ro 0,01 → lực 0,095 (đúng cảnh 0,10 của bài báo), biên
  0,03 → 0,316, biên 0,05 → 0,651, biên 0,07 → 0,903. Tại biên đúng
  R = α lực ≤ δ bất kể n lớn thế nào; biên κ = 1 (I = L/n) chỉ cho
  lực ~0,59–0,65 chứ không phải 90% — vượt ngưỡng κ không bảo đảm gì,
  đúng cảnh báo bài báo.
- **n90·I_min/L ổn định 1,38–1,61** (trung vị 1,45) trên 24 chính
  sách tổng hợp, khớp khoảng 1,41–1,71 của 40 chính sách lâm sàng;
  cận dưới lý thuyết chỉ 0,79. Tỉ số n90 HB/exact trung vị 1,40
  (bài báo 1,43).
- **Phạt Hoeffding–Bentkus nặng nhất khi bao phủ thấp.** Tỉ số tốc độ
  kl(ℓ̄‖α)/I_R = 0,276 tại C = 0,30 (phạt ~3,6 lần số ca), 0,674 tại
  C = 0,70, 0,989 tại C = 0,99: mỗi ca hoãn đóng góp đúng α vào loss
  nhưng kiểm định tổng quát phải phòng cả loss nhị phân cùng trung
  bình. Phía bao phủ HB không mất gì bậc nhất.
- **Tại biên, exact gần chạm δ còn HB/Hoeffding bảo thủ xa**: lực
  chứng nhận sai 0,043–0,047 (exact) so 0,007–0,016 (HB) và
  0,0005–0,003 (Hoeffding); cả hai ràng buộc cùng chạm biên thì lực
  exact sụp còn 0,002 — giá của intersection–union.
- **Betting thắng trung bình, thua hạn chót.** Kelly oracle DET:
  trung bình 307 ca (L/I = 293, bài báo 318), P(chứng nhận ≤ 734) =
  0,951 trong khi exact một lần tại 734 đạt 0,988. Chính sách cân
  bằng I_R = I_C có overhead trung bình/L/I = 1,35, lớn hơn hẳn ca
  một nút cổ chai — số hạng √L của bài báo.
- **Nhìn trộm phá vỡ δ**: kiểm tra p-value exact sau mỗi ca tới 500
  ca trên chính sách biên cho tỉ lệ chứng nhận sai 0,285 (gấp 5,7
  lần δ). Chứng nhận bất kỳ trong K = 20 chính sách biên: 0,591;
  Bonferroni δ/K kéo về 0,040.
- **Chọn bằng dữ liệu phát triển: càng nhiều dữ liệu, quy tắc
  rẻ-nhất càng tệ.** Trên mặt tiền 21 ứng viên, quy tắc
  rẻ-nhất-an-toàn-theo-ước-lượng chứng nhận 0,086 tại S/n = 0,25
  nhưng chỉ 0,028 tại S/n = 4 — dữ liệu tốt giúp nó chọn đúng chính
  sách chạm biên rẻ nhất, tức chính sách không chứng nhận được. Quy
  tắc thông tin κ = 1 đi ngược lại: 0,530 → 0,757 khi S/n tăng
  0,25 → 4, thắng quy tắc biên (0,05; 0,05) ở mọi S nhưng đắt hơn
  ~17%. P(bắt đầu | I = 2b) tại S = 4,26n là 0,82, khớp mốc 80% của
  Remark 4.2; tại S = 2,76n cả hai phía chỉ 0,67.
- **Bảng 14 bài báo tái lập tuyệt đối.** Ví dụ hai luật n = 150:
  exact 0,857 / 0,526, cận NP outcome-cấu-trúc 0,945, ID 0,946,
  episode 0,976 (risk-limiting) và 0,553 / 0,733 / 0,940
  (coverage-limiting), kiểm định episode của bài báo đạt 0,972.
  Thứ tự I ≤ I* ≤ I_ID ≤ Ī đúng từng phía. Lưu ý cài đặt: luật biên
  tilted tự do trên bản ghi ID phá tính nhất quán Σ và cho cận thấp
  giả (0,883 thay vì 0,946) — phải tối ưu trên simplex profile.
- **Hệ số tăng episode = 1/(1−s) kiểm chứng được**: hai luật tương
  quan ρ = −0,25/0/0,5/0,9 cho Ī_R/I_R = 2,73/2,00/1,33/1,05 so
  2/(1+ρ) = 2,67/2,00/1,33/1,05. Trên 69 hỗn hợp ngẫu nhiên nội
  miền, gain episode trung vị 1,96 (họ tổng hợp này có s ~ 0,5; họ
  lâm sàng của bài báo chỉ +6,5% vì các luật ngưỡng cùng một điểm số
  nên s nhỏ), trong khi gain ID trung vị đúng 1,0000 — ghi ID luật
  gần như vô ích, khớp mức +0,027% bài báo đo trên CROS-Mix.
- **Chứng nhận được đắt hơn an toàn rất nhiều**: trên mặt tiền tổng
  hợp, chính sách an toàn rẻ nhất có lực 0,009 tại 367 ca; rẻ nhất
  đạt I ≥ L/n đắt hơn +308% tại n = 367, +88% tại n = 5.000. Ghi
  episode chỉ đáng khi Ī/I vượt tỉ số chi phí ghi mỗi ca.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 benchmarks/bench_safecert.py    # 15 bảng, ~59 giây
```

Python thuần, không phụ thuộc ngoài (≥ 3.12 cho
`random.binomialvariate`).

## English summary

Toy-scale simulation of Wu & Rus, "Safe but Not Certified"
(arXiv:2612.26192): information per calibration case
I_min = min{C·kl(R‖α), kl(C‖γ)} for certifying a risk-controlled
stopping policy. Exact one-look power (no Monte Carlo) for the exact
binomial test vs Hoeffding–Bentkus vs Hoeffding, Kelly/mixture
betting, Σ-consistent record-type information rates with
Neyman–Pearson one-look bounds, and development-data policy
selection. Reproduces the paper's DET numbers (power 0.856/0.618 at
367 cases, n90 425/645/973 vs 431/658/986) and Table 14 exactly
(0.857/0.526 exact, NP bounds 0.945/0.946/0.976, complete-episode
test 0.972). Findings: margin 0.01 gives power 0.095 (the
cheapest-safe trap), κ = 1 margins give only ~0.6 power, HB penalty
reaches 3.6× at coverage 0.30, peeking inflates false certification
to 0.285, more development data makes cheapest-safe selection worse
(0.086 → 0.028) while information-rule selection improves
(0.530 → 0.757), and ID-log gain is ~0 while episode gain tracks
1/(1−s).
